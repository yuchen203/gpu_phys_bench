#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

namespace py = pybind11;

namespace ref_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it comes within the cloth's thickness of an edge of the same mesh.
    // Every vertex travels in a straight line from its start position to its
    // proposed end position over a step of duration 1. The nearest point of the
    // edge is the foot of the perpendicular pushed back onto the segment, so the
    // squared distance is not a polynomial in time and the contact times are
    // found by sampling it and then bisecting rather than by solving for them.
    // The distance, the sample count, the bisection count and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32, par_edge is int32, and all are C-contiguous:
    //
    //   par_x[c, i]     shape (3, num_vertices): component c of vertex i's
    //                   position at the start of the step, c = 0, 1, 2 for
    //                   x, y, z
    //   par_y[c, i]     shape (3, num_vertices): the same for its proposed
    //                   position at the end of the step
    //   par_edge[k, e]  shape (2, num_edges): endpoint k of edge e, an index
    //                   into the vertices
    //
    // The vertex count and the edge count are inferred from those shapes.
    // par_h is the thickness, a single positive scalar.
    //
    // --- the query ---------------------------------------------------------
    // For a vertex p and an edge (a, b), with E = b - a and W = p - a at time t,
    // the nearest point of the edge is at s = clamp((W . E) / (E . E), 0, 1),
    // s = 0 when E . E is 0, and
    //
    //   F(t) = | W - s E |^2 - h^2
    //
    // is at most 0 exactly when the pair is in contact. The pair's time of
    // impact is 0 if F(0) <= 0; otherwise F is evaluated at k / 64 for
    // k = 1 .. 64 in turn and the first k with F <= 0 brackets the crossing in
    // [ (k-1)/64 , k/64 ], which exactly thirty bisections then locate. If no
    // sample is at or below 0 the pair has no impact. A vertex is never tested
    // against an edge it is an endpoint of.
    //
    // Neither object stays where it starts, the two are not the same kind of
    // object and their bounds are not the same size, and the pair touches at a
    // distance rather than at a point, so the thickness has to be allowed for in
    // the search as well as in the test.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // edge it is not an endpoint of. A vertex that meets nothing reports 1, the
    // end of the step. Nothing is written to disk: the caller supplies the
    // destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Cells of the uniform grid the edges are binned into (the grid is coarsened to fit).
    static const int NCELLS = 1 << 17;
    // Blocks of the edge preparation kernel (grid-stride; one reduction per block).
    static const int PREPB = 128;
    // Threads per block of the query (one warp per vertex).
    static const int QTB = 128;
    // Cell size along every axis as a multiple of the mean edge-box extent along that axis;
    // the same multiple on all three, so no axis of the input is assumed to be special.
    static constexpr float CMUL = 4.0f;

    struct GridInfo
    {
        float ox, oy, oz;
        float ivx, ivy, ivz;
        int nx, ny, nz;
    };

    __global__ void kFill1(float *__restrict__ toi, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            toi[i] = 1.0f;
    }

    __device__ __forceinline__ void atomicMinF(float *addr, float v)
    {
        if (signbit(v))
            atomicMax((unsigned int *)addr, __float_as_uint(v));
        else
            atomicMin((int *)addr, __float_as_int(v));
    }
    __device__ __forceinline__ void atomicMaxF(float *addr, float v)
    {
        if (signbit(v))
            atomicMin((unsigned int *)addr, __float_as_uint(v));
        else
            atomicMax((int *)addr, __float_as_int(v));
    }

    // Per edge: its motion packed as a0, E0 = b0 - a0, da, dE (3 float4) and its swept box
    // (SoA, 6 x ne); globally: the bounds of all boxes and the summed box extent per axis.
    __global__ void kEdgePrep(const float *__restrict__ px,
                              const float *__restrict__ py,
                              const int *__restrict__ pe,
                              int nv, int ne,
                              float4 *__restrict__ emot,
                              float *__restrict__ eaabb,
                              float *__restrict__ gbounds,
                              float *__restrict__ gext)
    {
        float lo[3], hi[3], ext[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            lo[c] = 3.4e38f;
            hi[c] = -3.4e38f;
            ext[c] = 0.0f;
        }
        for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < ne;
             e += gridDim.x * blockDim.x)
        {
            int i0 = pe[e];
            int i1 = pe[ne + e];
            float a0[3], a1[3], b0[3], b1[3];
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                a0[c] = px[c * nv + i0];
                a1[c] = py[c * nv + i0];
                b0[c] = px[c * nv + i1];
                b1[c] = py[c * nv + i1];
            }
            float ex = b0[0] - a0[0], ey = b0[1] - a0[1], ez = b0[2] - a0[2];
            float dax = a1[0] - a0[0], day = a1[1] - a0[1], daz = a1[2] - a0[2];
            emot[3 * e + 0] = make_float4(a0[0], a0[1], a0[2], ex);
            emot[3 * e + 1] = make_float4(ey, ez, dax, day);
            emot[3 * e + 2] = make_float4(daz, (b1[0] - b0[0]) - dax,
                                          (b1[1] - b0[1]) - day,
                                          (b1[2] - b0[2]) - daz);
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                float mn = fminf(fminf(a0[c], a1[c]), fminf(b0[c], b1[c]));
                float mx = fmaxf(fmaxf(a0[c], a1[c]), fmaxf(b0[c], b1[c]));
                eaabb[c * ne + e] = mn;
                eaabb[(3 + c) * ne + e] = mx;
                lo[c] = fminf(lo[c], mn);
                hi[c] = fmaxf(hi[c], mx);
                ext[c] += mx - mn;
            }
        }

        typedef cub::BlockReduce<float, 256> BR;
        __shared__ typename BR::TempStorage ts;
        float bl[3], bh[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            bl[c] = BR(ts).Reduce(lo[c], cub::Min());
            __syncthreads();
            bh[c] = BR(ts).Reduce(hi[c], cub::Max());
            __syncthreads();
        }
        float se[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            se[c] = BR(ts).Sum(ext[c]);
            __syncthreads();
        }
        if (threadIdx.x == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                atomicMinF(gbounds + c, bl[c]);
                atomicMaxF(gbounds + 3 + c, bh[c]);
                atomicAdd(gext + c, se[c]);
            }
        }
    }

    // Grid over the edge boxes padded by h: cells CMUL x the mean box extent,
    // coarsened by 1.3x until the grid has fewer than NCELLS cells.
    __global__ void kGrid(const float *__restrict__ gbounds,
                          const float *__restrict__ gext, int ne, float h, GridInfo *g)
    {
        float cx = gext[0] / (float)ne * CMUL;
        float cy = gext[1] / (float)ne * CMUL;
        float cz = gext[2] / (float)ne * CMUL;
        float sx = gbounds[3] - gbounds[0] + 2.0f * h;
        float sy = gbounds[4] - gbounds[1] + 2.0f * h;
        float sz = gbounds[5] - gbounds[2] + 2.0f * h;
        cx = fmaxf(cx, 1e-8f);
        cy = fmaxf(cy, 1e-8f);
        cz = fmaxf(cz, 1e-8f);
        float fx, fy, fz;
        for (;;)
        {
            fx = floorf(sx / cx) + 1.0f;
            fy = floorf(sy / cy) + 1.0f;
            fz = floorf(sz / cz) + 1.0f;
            if (fx * fy * fz <= (float)(NCELLS - 1))
                break;
            cx *= 1.3f;
            cy *= 1.3f;
            cz *= 1.3f;
        }
        int nx = (int)fx, ny = (int)fy, nz = (int)fz;
        g->ox = gbounds[0] - h;
        g->oy = gbounds[1] - h;
        g->oz = gbounds[2] - h;
        g->ivx = 1.0f / cx;
        g->ivy = 1.0f / cy;
        g->ivz = 1.0f / cz;
        g->nx = nx;
        g->ny = ny;
        g->nz = nz;
    }

    __device__ __forceinline__ int clampi(int v, int a, int b)
    {
        return v < a ? a : (v > b ? b : v);
    }

    // Bin each edge into every cell its box overlaps: COUNT counts, otherwise it scatters
    // the edge index to the cell's next slot (cnt holds the running offsets). The warp walks
    // the cells of its edges in lockstep, and lanes on the same cell share one atomic.
    template <bool COUNT>
    __global__ void kBin(const float *__restrict__ eaabb, int ne,
                         const GridInfo *__restrict__ gi,
                         unsigned int *__restrict__ cnt,
                         int *__restrict__ entries, int ecap)
    {
        int e = blockIdx.x * blockDim.x + threadIdx.x;
        GridInfo g = *gi;
        int x0 = 0, y0 = 0, z0 = 0, nx = 0, nxy = 0, n = 0;
        if (e < ne)
        {
            x0 = clampi((int)floorf((eaabb[0 * ne + e] - g.ox) * g.ivx), 0, g.nx - 1);
            y0 = clampi((int)floorf((eaabb[1 * ne + e] - g.oy) * g.ivy), 0, g.ny - 1);
            z0 = clampi((int)floorf((eaabb[2 * ne + e] - g.oz) * g.ivz), 0, g.nz - 1);
            int x1 = clampi((int)floorf((eaabb[3 * ne + e] - g.ox) * g.ivx), 0, g.nx - 1);
            int y1 = clampi((int)floorf((eaabb[4 * ne + e] - g.oy) * g.ivy), 0, g.ny - 1);
            int z1 = clampi((int)floorf((eaabb[5 * ne + e] - g.oz) * g.ivz), 0, g.nz - 1);
            nx = x1 - x0 + 1;
            nxy = nx * (y1 - y0 + 1);
            n = nxy * (z1 - z0 + 1);
        }
        const unsigned FULL = 0xffffffffu;
        const int lane = threadIdx.x & 31;
        for (int s = 0; __any_sync(FULL, s < n); ++s)
        {
            int c = -1;
            if (s < n)
            {
                int r = s % nxy;
                c = ((z0 + s / nxy) * g.ny + (y0 + r / nx)) * g.nx + (x0 + r % nx);
            }
            unsigned peers = __match_any_sync(FULL, c);
            int leader = __ffs(peers) - 1;
            if (COUNT)
            {
                if (c >= 0 && lane == leader)
                    atomicAdd(cnt + c, (unsigned)__popc(peers));
            }
            else
            {
                unsigned int base = 0;
                if (c >= 0 && lane == leader)
                    base = atomicAdd(cnt + c, (unsigned)__popc(peers));
                base = __shfl_sync(FULL, base, leader);
                unsigned int p = base + __popc(peers & ((1u << lane) - 1u));
                if (c >= 0 && p < (unsigned int)ecap)
                    entries[p] = e;
            }
        }
    }

    // Thirty bisections of [hit - 1/64, hit]; stops early once the midpoint no longer moves,
    // which leaves the result unchanged.
    __device__ __forceinline__ float bisect30(float w0x, float w0y, float w0z,
                                              float e0x, float e0y, float e0z,
                                              float dwx, float dwy, float dwz,
                                              float dex, float dey, float dez,
                                              float h2, float hit)
    {
        float lo = hit - (1.0f / 64.0f), hi = hit;
#pragma unroll 5
        for (int b = 0; b < 30; ++b)
        {
            float m = 0.5f * (lo + hi);
            if (m == lo || m == hi)
                return m;
            float wx = w0x + m * dwx, wy = w0y + m * dwy, wz = w0z + m * dwz;
            float ex = e0x + m * dex, ey = e0y + m * dey, ez = e0z + m * dez;
            float ee2 = ex * ex + ey * ey + ez * ez;
            float we2 = wx * ex + wy * ey + wz * ez;
            float ss = (ee2 > 0.0f) ? fminf(fmaxf(__fdividef(we2, ee2), 0.0f), 1.0f) : 0.0f;
            float rx = wx - ss * ex, ry = wy - ss * ey, rz = wz - ss * ez;
            float DD = rx * rx + ry * ry + rz * rz;
            if (DD > h2)
                lo = m;
            else
                hi = m;
        }
        return 0.5f * (lo + hi);
    }

    // One warp per vertex: the lanes take the edges of the cells the vertex's swept box
    // (padded by h) overlaps. Samples are skipped only where they cannot be in contact: the
    // distance to the edge changes at most sqrt(L) per unit time, L the larger squared
    // relative speed of the endpoints, so (d - h) / sqrt(L) of time (with a 0.1% margin) is
    // contact-free. The warp keeps the smallest hit sample index so far, stops sampling beyond
    // it, and bisects only the pairs that hit at the final smallest index.
    __global__ __launch_bounds__(QTB, 10) void kQuery(const float *__restrict__ px,
                                                  const float *__restrict__ py,
                                                  int nv, float h,
                                                  const GridInfo *__restrict__ gi,
                                                  const unsigned int *__restrict__ start,
                                                  const int *__restrict__ entries,
                                                  const float4 *__restrict__ emot,
                                                  const int *__restrict__ pe, int ne,
                                                  unsigned int ecap,
                                                  float *__restrict__ toi)
    {
        int gt = blockIdx.x * blockDim.x + threadIdx.x;
        int i = gt >> 5;
        int lane = gt & 31;
        if (i >= nv)
            return;

        const float h2 = h * h;
        float p0x = px[i], p0y = px[nv + i], p0z = px[2 * nv + i];
        float dpx = py[i] - p0x, dpy = py[nv + i] - p0y, dpz = py[2 * nv + i] - p0z;

        GridInfo g = *gi;
        float qlx = fminf(p0x, p0x + dpx) - h, qhx = fmaxf(p0x, p0x + dpx) + h;
        float qly = fminf(p0y, p0y + dpy) - h, qhy = fmaxf(p0y, p0y + dpy) + h;
        float qlz = fminf(p0z, p0z + dpz) - h, qhz = fmaxf(p0z, p0z + dpz) + h;
        int x0 = clampi((int)floorf((qlx - g.ox) * g.ivx), 0, g.nx - 1);
        int x1 = clampi((int)floorf((qhx - g.ox) * g.ivx), 0, g.nx - 1);
        int y0 = clampi((int)floorf((qly - g.oy) * g.ivy), 0, g.ny - 1);
        int y1 = clampi((int)floorf((qhy - g.oy) * g.ivy), 0, g.ny - 1);
        int z0 = clampi((int)floorf((qlz - g.oz) * g.ivz), 0, g.nz - 1);
        int z1 = clampi((int)floorf((qhz - g.oz) * g.ivz), 0, g.nz - 1);

        int bk = 65, be = -1;
        float bt = 1.0f;
        int kmaxw = 64;

        bool done = false;
        for (int zc = z0; zc <= z1 && !done; ++zc)
        {
            for (int yc = y0; yc <= y1 && !done; ++yc)
            {
                const int cbase = (zc * g.ny + yc) * g.nx;
                // Clamped to the entry capacity: on overflow compute() rebins and reruns.
                const unsigned int rlo = min(start[cbase + x0], ecap);
                const unsigned int rhi = min(start[cbase + x1 + 1], ecap);
                for (unsigned int blk = rlo; blk < rhi; blk += 32)
                {
                    {
                        int bw = (int)__reduce_min_sync(0xffffffffu, (unsigned int)bk);
                        if (bw == 0) { done = true; break; }
                        kmaxw = bw > 64 ? 64 : bw;
                    }
                    unsigned int j = blk + lane;
                    if (j >= rhi) continue;
                    const int kmax = kmaxw < bk ? kmaxw : bk;
                    {
                    int ei = entries[j];
                    float4 A = emot[3 * ei + 0];
                    float4 B = emot[3 * ei + 1];
                    float4 C = emot[3 * ei + 2];
                    float w0x = p0x - A.x, w0y = p0y - A.y, w0z = p0z - A.z;
                    float e0x = A.w, e0y = B.x, e0z = B.y;
                    float dwx = dpx - B.z, dwy = dpy - B.w, dwz = dpz - C.x;
                    float dex = C.y, dey = C.z, dez = C.w;

                    float ee = e0x * e0x + e0y * e0y + e0z * e0z;
                    float we = w0x * e0x + w0y * e0y + w0z * e0z;
                    float sp = (ee > 0.0f) ? fminf(fmaxf(__fdividef(we, ee), 0.0f), 1.0f) : 0.0f;
                    float qx = w0x - sp * e0x, qy = w0y - sp * e0y, qz = w0z - sp * e0z;
                    float D = qx * qx + qy * qy + qz * qz;
                    if (D <= h2)
                    {
                        if (pe[ei] != i && pe[ne + ei] != i)
                        {
                            bk = 0;
                            be = -1;
                        }
                        continue;
                    }

                    float ax = dwx, ay = dwy, az = dwz;
                    float bx = dwx - dex, by = dwy - dey, bz = dwz - dez;
                    float L = fmaxf(ax * ax + ay * ay + az * az,
                                    bx * bx + by * by + bz * bz);
                    if (L <= 0.0f)
                        continue;
                    float invL = (64.0f * 0.999f) * rsqrtf(L);

                    int k = 1;
                    {
                        int n0 = (int)((D * rsqrtf(D) - h) * invL);
                        if (n0 > 1)
                            k = n0;
                    }
                    int khit = -1;
                    while (k <= kmax)
                    {
                        float t = (float)k * (1.0f / 64.0f);
                        float wx = w0x + t * dwx, wy = w0y + t * dwy, wz = w0z + t * dwz;
                        float ex = e0x + t * dex, ey = e0y + t * dey, ez = e0z + t * dez;
                        float ee2 = ex * ex + ey * ey + ez * ez;
                        float we2 = wx * ex + wy * ey + wz * ez;
                        float ss = (ee2 > 0.0f) ? fminf(fmaxf(__fdividef(we2, ee2), 0.0f), 1.0f) : 0.0f;
                        float rx = wx - ss * ex, ry = wy - ss * ey, rz = wz - ss * ez;
                        float DD = rx * rx + ry * ry + rz * rz;
                        if (DD <= h2)
                        {
                            khit = k;
                            break;
                        }
                        int n = (int)((DD * rsqrtf(DD) - h) * invL);
                        k += (n > 1 ? n : 1);
                    }
                    if (khit < 0)
                        continue;
                    if (khit < bk)
                    {
                        bk = khit;
                        be = ei;
                        bt = 1.0f;
                    }
                    else if (khit == bk)
                    {
                        bt = fminf(bt, bisect30(w0x, w0y, w0z, e0x, e0y, e0z,
                                                dwx, dwy, dwz, dex, dey, dez,
                                                h2, (float)khit * (1.0f / 64.0f)));
                    }
                    }
                }
            }
        }

        int kmin = (int)__reduce_min_sync(0xffffffffu, (unsigned int)bk);
        float best = 1.0f;
        if (bk == kmin && kmin <= 64)
        {
            if (be >= 0)
            {
                float4 A = emot[3 * be + 0];
                float4 B = emot[3 * be + 1];
                float4 C = emot[3 * be + 2];
                float w0x = p0x - A.x, w0y = p0y - A.y, w0z = p0z - A.z;
                float e0x = A.w, e0y = B.x, e0z = B.y;
                float dwx = dpx - B.z, dwy = dpy - B.w, dwz = dpz - C.x;
                float dex = C.y, dey = C.z, dez = C.w;
                bt = fminf(bt, bisect30(w0x, w0y, w0z, e0x, e0y, e0z,
                                        dwx, dwy, dwz, dex, dey, dez,
                                        h2, (float)bk * (1.0f / 64.0f)));
            }
            best = (kmin == 0) ? 0.0f : bt;
        }
        best = __uint_as_float(__reduce_min_sync(0xffffffffu, __float_as_uint(best)));
        if (lane == 0)
            toi[i] = best;
    }

    class CcdVe
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   py::array_t<int, py::array::c_style> par_edge,
                   float par_h)
        {
            auto bx = par_x.request(), by = par_y.request(), be = par_edge.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (be.ndim != 2 || be.shape[0] != 2)
                throw std::runtime_error("par_edge must have shape (2, num_edges)");
            num_edges_ = static_cast<int>(be.shape[1]);
            if (!(par_h > 0.0f))
                throw std::runtime_error("par_h must be positive");
            par_h_ = par_h;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_par_edge_, sizeof(int) * 2 * num_edges_), "cudaMalloc par_edge");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");
            ck(cudaMemcpy(d_par_edge_, be.ptr, sizeof(int) * 2 * num_edges_,
                          cudaMemcpyHostToDevice), "H2D par_edge");

            allocate();
            ck(cudaDeviceSynchronize(), "input");
        }

        // (2) exec: run compute() between two CUDA events and return the GPU
        // time in milliseconds. The device is synchronized before the stop
        // event, so every piece of GPU work compute() issues is timed.
        float exec()
        {
            cudaEvent_t start, stop;
            ck(cudaEventCreate(&start), "cudaEventCreate");
            ck(cudaEventCreate(&stop), "cudaEventCreate");
            ck(cudaEventRecord(start), "cudaEventRecord");

            compute();

            ck(cudaDeviceSynchronize(), "compute");
            ck(cudaEventRecord(stop), "cudaEventRecord");
            ck(cudaEventSynchronize(stop), "cudaEventSynchronize");
            ck(cudaGetLastError(), "compute");

            float elapsed_ms = 0.0f;
            ck(cudaEventElapsedTime(&elapsed_ms, start, stop), "cudaEventElapsedTime");
            cudaEventDestroy(start);
            cudaEventDestroy(stop);
            return elapsed_ms;
        }

        // (3) output: copy the output device buffer into the provided numpy
        // array of shape (num_vertices,).
        void output(py::array_t<float, py::array::c_style> o_toi)
        {
            auto bt = o_toi.request();
            if (bt.ndim != 1 || bt.shape[0] != num_vertices_)
                throw std::runtime_error("o_toi must have shape (num_vertices,)");
            ck(cudaMemcpy(bt.ptr, d_o_toi_, sizeof(float) * num_vertices_,
                          cudaMemcpyDeviceToHost), "D2H o_toi");
        }

        ~CcdVe()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_par_edge_);
            cudaFree(d_o_toi_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0, num_edges_ = 0;
        float par_h_ = 0.0f;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Input device buffer, laid out exactly as par_edge: int32,
        // (2, num_edges), row-major. compute() may overwrite it.
        int *d_par_edge_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            nv = num_vertices_;
            ne = num_edges_;
            h = par_h_;
            ecap = (int)(48ll * (long long)ne + 1024ll);

            ck(cudaMalloc(&d_emot, sizeof(float4) * 3 * ne), "malloc emot");
            ck(cudaMalloc(&d_eaabb, sizeof(float) * 6 * ne), "malloc eaabb");
            ck(cudaMalloc(&d_cnt, sizeof(unsigned int) * (NCELLS + 1)), "malloc cnt");
            ck(cudaMalloc(&d_start, sizeof(unsigned int) * (NCELLS + 1)), "malloc start");
            ck(cudaMalloc(&d_entries, sizeof(int) * (size_t)ecap), "malloc entries");
            ck(cudaMalloc(&d_gi, sizeof(GridInfo)), "malloc gi");
            ck(cudaMalloc(&d_bounds, sizeof(float) * 6), "malloc bounds");
            ck(cudaMalloc(&d_ext, sizeof(float) * 3), "malloc ext");
            ck(cudaMallocHost(&h_total, sizeof(unsigned int)), "malloc host total");

            // a size query only: with a null buffer cub launches nothing
            tmp_bytes = 0;
            cub::DeviceScan::ExclusiveSum((void *)nullptr, tmp_bytes,
                                          (unsigned int *)nullptr,
                                          (unsigned int *)nullptr, NCELLS + 1);
            ck(cudaMalloc(&d_tmp, tmp_bytes), "malloc tmp");
        }

        void compute()
        {
            if (nv == 0)
                return;
            if (ne == 0)
            {
                kFill1<<<(nv + 255) / 256, 256>>>(d_o_toi_, nv);
                return;
            }
            float initb[6] = {3.4e38f, 3.4e38f, 3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
            ck(cudaMemcpyAsync(d_bounds, initb, sizeof(initb), cudaMemcpyHostToDevice, 0), "init bounds");
            ck(cudaMemsetAsync(d_ext, 0, sizeof(float) * 3, 0), "clear ext");
            ck(cudaMemsetAsync(d_cnt, 0, sizeof(unsigned int) * (NCELLS + 1), 0), "clear cnt");

            int nb = (ne + 255) / 256;
            int pb = nb < PREPB ? nb : PREPB;
            kEdgePrep<<<pb, 256>>>(d_par_x_, d_par_y_, d_par_edge_, nv, ne, d_emot, d_eaabb,
                                   d_bounds, d_ext);
            kGrid<<<1, 1>>>(d_bounds, d_ext, ne, h, d_gi);
            kBin<true><<<nb, 256>>>(d_eaabb, ne, d_gi, d_cnt, nullptr, ecap);
            ck(cub::DeviceScan::ExclusiveSum(d_tmp, tmp_bytes, d_cnt, d_start,
                                             NCELLS + 1, 0), "scan");
            for (;;)
            {
                ck(cudaMemcpyAsync(d_cnt, d_start, sizeof(unsigned int) * (NCELLS + 1),
                                   cudaMemcpyDeviceToDevice, 0), "copy start");
                kBin<false><<<nb, 256>>>(d_eaabb, ne, d_gi, d_cnt, d_entries, ecap);

                int threads = QTB;
                int blocks = (int)(((long long)nv * 32 + threads - 1) / threads);
                kQuery<<<blocks, threads>>>(d_par_x_, d_par_y_, nv, h, d_gi, d_start, d_entries,
                                            d_emot, d_par_edge_, ne, (unsigned int)ecap, d_o_toi_);

                // The entry count depends on the data: if it exceeded the reserve, grow the
                // entry buffer and bin and query again.
                ck(cudaMemcpyAsync(h_total, d_start + NCELLS, sizeof(unsigned int),
                                   cudaMemcpyDeviceToHost, 0), "total");
                ck(cudaStreamSynchronize(0), "total sync");
                if (*h_total <= (unsigned int)ecap)
                    break;
                cudaFree(d_entries);
                d_entries = nullptr;
                ecap = (int)*h_total;
                ck(cudaMalloc(&d_entries, sizeof(int) * (size_t)ecap), "malloc entries");
            }
        }

        void release()
        {
            cudaFree(d_emot);
            cudaFree(d_eaabb);
            cudaFree(d_cnt);
            cudaFree(d_start);
            cudaFree(d_entries);
            cudaFree(d_gi);
            cudaFree(d_bounds);
            cudaFree(d_ext);
            cudaFree(d_tmp);
            cudaFreeHost(h_total);
            h_total = nullptr;
            d_eaabb = d_bounds = d_ext = nullptr;
            d_entries = nullptr;
            d_emot = nullptr;
            d_cnt = d_start = nullptr;
            d_gi = nullptr;
            d_tmp = nullptr;
            tmp_bytes = 0;
        }

        int nv = 0, ne = 0, ecap = 0;
        float h = 0.0f;
        float4 *d_emot = nullptr;
        float *d_eaabb = nullptr;
        unsigned int *d_cnt = nullptr, *d_start = nullptr;
        int *d_entries = nullptr;
        GridInfo *d_gi = nullptr;
        float *d_bounds = nullptr, *d_ext = nullptr;
        void *d_tmp = nullptr;
        size_t tmp_bytes = 0;
        unsigned int *h_total = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(ccd_ve_ref, m)
{
    m.doc() = "pybind11 + CUDA: vertex-edge continuous collision detection for cloth";

    py::class_<ref_impl::CcdVe>(m, "CcdVe")
        .def(py::init<>())
        .def("input", &ref_impl::CcdVe::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_edge"), py::arg("par_h"),
             "Input the start and end vertex positions, the edge endpoints and"
             " the thickness, copy the arrays to the device, keep the scalars,"
             " and allocate.")
        .def("exec", &ref_impl::CcdVe::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::CcdVe::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
