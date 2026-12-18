#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it passes through a triangle of the same mesh. Every vertex travels
    // in a straight line from its start position to its proposed end position
    // over a step of duration 1, so the signed volume of the tetrahedron a
    // vertex spans with a triangle is a cubic in time, and a crossing is a root
    // of it at which the vertex is also over the triangle. The cubic, the
    // procedure that locates its roots, the inside test and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32, par_face is int32, and all are C-contiguous:
    //
    //   par_x[c, i]    shape (3, num_vertices): component c of vertex i's
    //                  position at the start of the step, c = 0, 1, 2 for
    //                  x, y, z
    //   par_y[c, i]    shape (3, num_vertices): the same for its proposed
    //                  position at the end of the step
    //   par_face[k, f] shape (3, num_faces): the k-th corner of face f,
    //                  an index into the vertices
    //
    // The vertex count and the face count are inferred from those shapes.
    //
    // --- the query ---------------------------------------------------------
    // For a vertex p and a triangle (a, b, c), with A = b - a, B = c - a and
    // C = p - a each linear in t, the cubic f(t) = C . (A x B) has
    //
    //   k0 = A0 x B0,  k1 = A0 x dB + dA x B0,  k2 = dA x dB
    //   c0 = C0 . k0,  c1 = C0 . k1 + dC . k0
    //   c2 = C0 . k2 + dC . k1,  c3 = dC . k2
    //
    // Its roots in [0, 1] are taken in increasing order, isolated by the roots
    // of the derivative and then located by exactly thirty bisections, and the
    // first one at which the vertex is over the triangle -- all three
    // barycentric weights at least zero -- is the pair's time of impact. A
    // crossing that fails that test does not end the search. A vertex is never
    // tested against a triangle it is a corner of.
    //
    // A vertex sweeps a segment during the step and a triangle sweeps the
    // volume between its two poses, so neither is where it starts, and a
    // triangle's bound is much larger than a vertex's.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // triangle. A vertex that passes through nothing reports 1, the end of the
    // step. Nothing is written to disk: the caller supplies the destination
    // array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Threads per block of the face kernels and of the query.
    constexpr int TB = 64;
    constexpr int QTB = 64;
    constexpr int QW = QTB / 32;
    // Grid cell = CELLMUL x the largest per-axis extent of a face's swept box, so a box spans
    // at most ITEMSPAN = 2 cells per axis and a face has at most ITEMCAP = 8 cell items.
    constexpr float CELLMUL = 1.2f;
    constexpr int ITEMSPAN = 2;
    constexpr int ITEMCAP = ITEMSPAN * ITEMSPAN * ITEMSPAN;

    // Uniform grid, plus the per-axis scale of the 16-bit quantized boxes.
    struct G { float lo[3], inv, qs[3]; int dim[3], ncell; };

    __device__ __forceinline__ unsigned packq(float lo, float hi, float org, float sc)
    {
        int a = (int)floorf((lo - org) * sc), b = (int)ceilf((hi - org) * sc);
        a = a < 0 ? 0 : (a > 65535 ? 65535 : a);
        b = b < 0 ? 0 : (b > 65535 ? 65535 : b);
        return (unsigned)a | ((unsigned)b << 16);
    }
    __device__ __forceinline__ int cidx(int i, int j, int k, G g)
    { return (k * g.dim[1] + j) * g.dim[0] + i; }
    __device__ __forceinline__ int clampi(int a, int n) { return a < 0 ? 0 : (a >= n ? n - 1 : a); }

    __device__ __forceinline__ unsigned ford(float f)
    { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
    static inline float unford(unsigned u)
    { unsigned v = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u; float f; memcpy(&f, &v, 4); return f; }

    // Evaluator-only widening (> 0) or narrowing (< 0) of the inside test; 0 is the
    // specified test.
    __constant__ float c_inside_margin = 0.0f;

    __device__ __forceinline__ float cub_f(float c0, float c1, float c2, float c3, float t)
    { return c0 + t * (c1 + t * (c2 + t * c3)); }

    // Time of impact of vertex p against face (a, b, c), each given by its start position and
    // its displacement over the step; 2 if the pair has no impact.
    __device__ float pair_toi(float3 p0, float3 dp, float3 a0, float3 da,
                              float3 b0, float3 db, float3 c0v, float3 dc)
    {
        float3 A0 = make_float3(b0.x - a0.x, b0.y - a0.y, b0.z - a0.z);
        float3 dA = make_float3(db.x - da.x, db.y - da.y, db.z - da.z);
        float3 B0 = make_float3(c0v.x - a0.x, c0v.y - a0.y, c0v.z - a0.z);
        float3 dB = make_float3(dc.x - da.x, dc.y - da.y, dc.z - da.z);
        float3 C0 = make_float3(p0.x - a0.x, p0.y - a0.y, p0.z - a0.z);
        float3 dC = make_float3(dp.x - da.x, dp.y - da.y, dp.z - da.z);

        float3 k0 = make_float3(A0.y * B0.z - A0.z * B0.y, A0.z * B0.x - A0.x * B0.z,
                                A0.x * B0.y - A0.y * B0.x);
        float3 k1 = make_float3(A0.y * dB.z - A0.z * dB.y + dA.y * B0.z - dA.z * B0.y,
                                A0.z * dB.x - A0.x * dB.z + dA.z * B0.x - dA.x * B0.z,
                                A0.x * dB.y - A0.y * dB.x + dA.x * B0.y - dA.y * B0.x);
        float3 k2 = make_float3(dA.y * dB.z - dA.z * dB.y, dA.z * dB.x - dA.x * dB.z,
                                dA.x * dB.y - dA.y * dB.x);

        float e0 = C0.x * k0.x + C0.y * k0.y + C0.z * k0.z;
        float e1 = C0.x * k1.x + C0.y * k1.y + C0.z * k1.z + dC.x * k0.x + dC.y * k0.y + dC.z * k0.z;
        float e2 = C0.x * k2.x + C0.y * k2.y + C0.z * k2.z + dC.x * k1.x + dC.y * k1.y + dC.z * k1.z;
        float e3 = dC.x * k2.x + dC.y * k2.y + dC.z * k2.z;

        float sp[4];
        int ns = 0;
        sp[ns++] = 0.f;
        if (e3 == 0.f)
        {
            if (e2 != 0.f)
            {
                float r = -e1 / (2.f * e2);
                if (r > 0.f && r < 1.f) sp[ns++] = r;
            }
        }
        else
        {
            float disc = 4.f * e2 * e2 - 12.f * e3 * e1;
            if (disc >= 0.f)
            {
                float s = sqrtf(disc);
                float q = -0.5f * (2.f * e2 + (e2 >= 0.f ? s : -s));
                float r1 = q / (3.f * e3);
                if (r1 > 0.f && r1 < 1.f) sp[ns++] = r1;
                if (q != 0.f)
                {
                    float r2 = e1 / q;
                    if (r2 > 0.f && r2 < 1.f) sp[ns++] = r2;
                }
            }
        }
        sp[ns++] = 1.f;
#pragma unroll
        for (int a = 1; a < 4; ++a)
        {
            if (a >= ns) break;
            float v = sp[a]; int b = a - 1;
            while (b >= 0 && sp[b] > v) { sp[b + 1] = sp[b]; --b; }
            sp[b + 1] = v;
        }

        for (int s_ = 0; s_ + 1 < ns; ++s_)
        {
            float lo = sp[s_], hi = sp[s_ + 1];
            if (hi <= lo) continue;
            float flo = cub_f(e0, e1, e2, e3, lo), fhi = cub_f(e0, e1, e2, e3, hi);
            float root;
            if (flo == 0.f) root = lo;
            else if (fhi == 0.f) root = hi;
            else if ((flo > 0.f) == (fhi > 0.f)) continue;
            else
            {
                // 30 bisection steps: a midpoint replaces L only when f there is nonzero with
                // the sign of f(lo); otherwise, a zero included, it replaces H.
                float L = lo, H = hi;
                const bool pos = flo > 0.f;
                for (int it = 0; it < 30; ++it)
                {
                    float m = 0.5f * (L + H);
                    float fm = cub_f(e0, e1, e2, e3, m);
                    if (fm != 0.f && (fm > 0.f) == pos) L = m;
                    else H = m;
                }
                root = 0.5f * (L + H);
            }
            float t = root;
            float3 A = make_float3(a0.x + t * da.x, a0.y + t * da.y, a0.z + t * da.z);
            float3 B = make_float3(b0.x + t * db.x, b0.y + t * db.y, b0.z + t * db.z);
            float3 C = make_float3(c0v.x + t * dc.x, c0v.y + t * dc.y, c0v.z + t * dc.z);
            float3 P = make_float3(p0.x + t * dp.x, p0.y + t * dp.y, p0.z + t * dp.z);
            float3 u1 = make_float3(B.x - A.x, B.y - A.y, B.z - A.z);
            float3 u2 = make_float3(C.x - A.x, C.y - A.y, C.z - A.z);
            float3 nn = make_float3(u1.y * u2.z - u1.z * u2.y, u1.z * u2.x - u1.x * u2.z,
                                    u1.x * u2.y - u1.y * u2.x);
            float d = nn.x * nn.x + nn.y * nn.y + nn.z * nn.z;
            if (d == 0.f) continue;
            float3 g1 = make_float3(C.x - B.x, C.y - B.y, C.z - B.z);
            float3 h1 = make_float3(P.x - B.x, P.y - B.y, P.z - B.z);
            float uu = ((g1.y * h1.z - g1.z * h1.y) * nn.x + (g1.z * h1.x - g1.x * h1.z) * nn.y
                        + (g1.x * h1.y - g1.y * h1.x) * nn.z) / d;
            float3 g2 = make_float3(A.x - C.x, A.y - C.y, A.z - C.z);
            float3 h2 = make_float3(P.x - C.x, P.y - C.y, P.z - C.z);
            float vv = ((g2.y * h2.z - g2.z * h2.y) * nn.x + (g2.z * h2.x - g2.x * h2.z) * nn.y
                        + (g2.x * h2.y - g2.y * h2.x) * nn.z) / d;
            float ww = 1.f - uu - vv;
            if (uu >= -c_inside_margin && vv >= -c_inside_margin && ww >= -c_inside_margin) return t;
        }
        return 2.f;
    }

    __global__ void k_fill1(float *__restrict__ toi, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) toi[i] = 1.f;
    }

    // Swept box of each face (the hull of its three corners at the start and the end), and,
    // reduced over all faces, the bounds of the boxes and their largest per-axis extent, as
    // ford() keys.
    __global__ void k_faceaabb(const float *__restrict__ x, const float *__restrict__ y,
                               const int *__restrict__ face, int nv, int nf,
                               float4 *__restrict__ bb, unsigned *__restrict__ b)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
        unsigned hi[4] = {0u, 0u, 0u, 0u};
        for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < nf; f += gridDim.x * blockDim.x)
        {
            float l[3], h[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) { l[c] = 1e30f; h[c] = -1e30f; }
#pragma unroll
            for (int k = 0; k < 3; ++k)
            {
                int v = __ldg(&face[(size_t)k * nf + f]);
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    float xa = __ldg(&x[(size_t)c * nv + v]), ya = __ldg(&y[(size_t)c * nv + v]);
                    l[c] = fminf(l[c], fminf(xa, ya));
                    h[c] = fmaxf(h[c], fmaxf(xa, ya));
                }
            }
            bb[2 * f] = make_float4(l[0], l[1], l[2], 0.f);
            bb[2 * f + 1] = make_float4(h[0], h[1], h[2], 0.f);
            float ext = 0.f;
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = min(lo[c], ford(l[c]));
                hi[c] = max(hi[c], ford(h[c]));
                ext = fmaxf(ext, h[c] - l[c]);
            }
            hi[3] = max(hi[3], ford(ext));
        }
        __shared__ unsigned sm[7 * 32];
        unsigned mask = 0xffffffffu;
#pragma unroll
        for (int off = 16; off; off >>= 1)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = min(lo[c], __shfl_down_sync(mask, lo[c], off));
                hi[c] = max(hi[c], __shfl_down_sync(mask, hi[c], off));
            }
            hi[3] = max(hi[3], __shfl_down_sync(mask, hi[3], off));
        }
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
        if (lane == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c) { sm[c * 32 + warp] = lo[c]; sm[(3 + c) * 32 + warp] = hi[c]; }
            sm[6 * 32 + warp] = hi[3];
        }
        __syncthreads();
        if (threadIdx.x == 0)
        {
            unsigned q[7];
#pragma unroll
            for (int t = 0; t < 7; ++t) q[t] = sm[t * 32];
            for (int w = 1; w < nw; ++w)
            {
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    q[c] = min(q[c], sm[c * 32 + w]);
                    q[3 + c] = max(q[3 + c], sm[(3 + c) * 32 + w]);
                }
                q[6] = max(q[6], sm[6 * 32 + w]);
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) { atomicMin(&b[c], q[c]); atomicMax(&b[3 + c], q[3 + c]); }
            atomicMax(&b[6], q[6]);
        }
    }

    __device__ __forceinline__ void cellrange(float4 L, float4 H, G g, int *a0, int *a1)
    {
        a0[0] = clampi((int)((L.x - g.lo[0]) * g.inv), g.dim[0]);
        a1[0] = clampi((int)((H.x - g.lo[0]) * g.inv), g.dim[0]);
        a0[1] = clampi((int)((L.y - g.lo[1]) * g.inv), g.dim[1]);
        a1[1] = clampi((int)((H.y - g.lo[1]) * g.inv), g.dim[1]);
        a0[2] = clampi((int)((L.z - g.lo[2]) * g.inv), g.dim[2]);
        a1[2] = clampi((int)((H.z - g.lo[2]) * g.inv), g.dim[2]);
    }

    __device__ __forceinline__ unsigned lmask_lt()
    { unsigned m; asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m)); return m; }

    // Count every face in each cell its box overlaps; the warp walks the (at most ITEMCAP)
    // cells of its faces in lockstep and lanes on the same cell share one atomic.
    __global__ void k_cellcount(const float4 *__restrict__ bb, int nf, G g, int *__restrict__ cnt)
    {
        const unsigned FULL = 0xffffffffu;
        int f = blockIdx.x * blockDim.x + threadIdx.x;
        int a0[3] = {0, 0, 0}, a1[3] = {-1, -1, -1};
        if (f < nf) cellrange(bb[2 * f], bb[2 * f + 1], g, a0, a1);
#pragma unroll
        for (int t = 0; t < ITEMCAP; ++t)
        {
            int i = a0[0] + t % ITEMSPAN, j = a0[1] + (t / ITEMSPAN) % ITEMSPAN,
                k = a0[2] + t / (ITEMSPAN * ITEMSPAN);
            int q = (i <= a1[0] && j <= a1[1] && k <= a1[2]) ? cidx(i, j, k, g) : -1;
            unsigned peers = __match_any_sync(FULL, q);
            if (q >= 0 && (__ffs(peers) - 1) == (int)(threadIdx.x & 31))
                atomicAdd(&cnt[q + 1], __popc(peers));
        }
    }

    // Scatter (face, quantized box) records into the cells, as k_cellcount counted them.
    __global__ void k_cellfill(const float4 *__restrict__ bb,
                              int nf, G g, const int *__restrict__ st, int *__restrict__ fill,
                              uint4 *__restrict__ items)
    {
        const unsigned FULL = 0xffffffffu;
        const int lane = threadIdx.x & 31;
        int f = blockIdx.x * blockDim.x + threadIdx.x;
        int a0[3] = {0, 0, 0}, a1[3] = {-1, -1, -1};
        uint4 rec = make_uint4(0u, 0u, 0u, 0u);
        if (f < nf)
        {
            float4 L = bb[2 * f], H = bb[2 * f + 1];
            cellrange(L, H, g, a0, a1);
            rec = make_uint4((unsigned)f, packq(L.x, H.x, g.lo[0], g.qs[0]),
                             packq(L.y, H.y, g.lo[1], g.qs[1]),
                             packq(L.z, H.z, g.lo[2], g.qs[2]));
        }
#pragma unroll
        for (int t = 0; t < ITEMCAP; ++t)
        {
            int i = a0[0] + t % ITEMSPAN, j = a0[1] + (t / ITEMSPAN) % ITEMSPAN,
                k = a0[2] + t / (ITEMSPAN * ITEMSPAN);
            int q = (i <= a1[0] && j <= a1[1] && k <= a1[2]) ? cidx(i, j, k, g) : -1;
            unsigned peers = __match_any_sync(FULL, q);
            if (q >= 0)
            {
                int leader = __ffs(peers) - 1;
                int base = 0;
                if (lane == leader) base = atomicAdd(&fill[q], __popc(peers));
                base = __shfl_sync(peers, base, leader);
                items[__ldg(&st[q]) + base + __popc(peers & lmask_lt())] = rec;
            }
        }
    }

    // Per-warp queue of (query lane, face corners) pairs that passed the box and corner tests.
    struct WQ { int lane[QW][64]; int v[QW][192]; };

    // Solve up to 32 queued pairs, one per lane; the result goes to the queuing lane's vertex.
    __device__ __forceinline__ void wq_drain(WQ &s, int warp, int lane, int cnt,
                                             float3 p0, float3 dp,
                                             const float *__restrict__ x,
                                             const float *__restrict__ y, int nv,
                                             int *__restrict__ sbest, int wbase)
    {
        const unsigned FULL = 0xffffffffu;
        bool go = lane < cnt;
        int e = go ? lane : 0;
        int pl = s.lane[warp][e];
        float px = __shfl_sync(FULL, p0.x, pl), py = __shfl_sync(FULL, p0.y, pl),
              pz = __shfl_sync(FULL, p0.z, pl);
        float qx = __shfl_sync(FULL, dp.x, pl), qy = __shfl_sync(FULL, dp.y, pl),
              qz = __shfl_sync(FULL, dp.z, pl);
        if (!go) return;
        int ia = s.v[warp][3 * e], ib = s.v[warp][3 * e + 1], ic = s.v[warp][3 * e + 2];
        float3 A0 = make_float3(__ldg(&x[ia]), __ldg(&x[nv + ia]), __ldg(&x[2 * nv + ia]));
        float3 A1 = make_float3(__ldg(&y[ia]), __ldg(&y[nv + ia]), __ldg(&y[2 * nv + ia]));
        float3 B0 = make_float3(__ldg(&x[ib]), __ldg(&x[nv + ib]), __ldg(&x[2 * nv + ib]));
        float3 B1 = make_float3(__ldg(&y[ib]), __ldg(&y[nv + ib]), __ldg(&y[2 * nv + ib]));
        float3 C0 = make_float3(__ldg(&x[ic]), __ldg(&x[nv + ic]), __ldg(&x[2 * nv + ic]));
        float3 C1 = make_float3(__ldg(&y[ic]), __ldg(&y[nv + ic]), __ldg(&y[2 * nv + ic]));
        float t = pair_toi(make_float3(px, py, pz), make_float3(qx, qy, qz),
                           A0, make_float3(A1.x - A0.x, A1.y - A0.y, A1.z - A0.z),
                           B0, make_float3(B1.x - B0.x, B1.y - B0.y, B1.z - B0.z),
                           C0, make_float3(C1.x - C0.x, C1.y - C0.y, C1.z - C0.z));
        if (t < 1.f) atomicMin(&sbest[wbase + pl], __float_as_int(t));
    }

    // One thread per vertex walks the items of the cells its swept segment overlaps; the warp
    // pools the survivors of the quantized-box and corner tests and solves them 32 at a time.
    __global__ __launch_bounds__(QTB) void k_queryw(
        const float *__restrict__ x, const float *__restrict__ y,
        const int *__restrict__ face, const int *__restrict__ st,
        const uint4 *__restrict__ items, int nv, int nf, G g, float *__restrict__ toi)
    {
        const unsigned FULL = 0xffffffffu;
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wbase = warp << 5;
        __shared__ WQ s;
        __shared__ int sbest[QTB];
        sbest[threadIdx.x] = __float_as_int(1.f);

        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        bool active = i < nv;
        float3 p0 = make_float3(0.f, 0.f, 0.f), dp = p0;
        float vlo[3] = {0.f, 0.f, 0.f}, vhi[3] = {0.f, 0.f, 0.f};
        int nc[3] = {0, 0, 0}, qbase = 0, vq0[3] = {0, 0, 0}, vq1[3] = {0, 0, 0};
        if (active)
        {
            p0 = make_float3(__ldg(&x[i]), __ldg(&x[nv + i]), __ldg(&x[2 * nv + i]));
            float3 p1 = make_float3(__ldg(&y[i]), __ldg(&y[nv + i]), __ldg(&y[2 * nv + i]));
            dp = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
            vlo[0] = fminf(p0.x, p1.x); vhi[0] = fmaxf(p0.x, p1.x);
            vlo[1] = fminf(p0.y, p1.y); vhi[1] = fmaxf(p0.y, p1.y);
            vlo[2] = fminf(p0.z, p1.z); vhi[2] = fmaxf(p0.z, p1.z);
            int c0 = clampi((int)((vlo[0] - g.lo[0]) * g.inv), g.dim[0]);
            int c1 = clampi((int)((vlo[1] - g.lo[1]) * g.inv), g.dim[1]);
            int c2 = clampi((int)((vlo[2] - g.lo[2]) * g.inv), g.dim[2]);
            nc[0] = clampi((int)((vhi[0] - g.lo[0]) * g.inv), g.dim[0]) - c0 + 1;
            nc[1] = clampi((int)((vhi[1] - g.lo[1]) * g.inv), g.dim[1]) - c1 + 1;
            nc[2] = clampi((int)((vhi[2] - g.lo[2]) * g.inv), g.dim[2]) - c2 + 1;
            qbase = (c2 * g.dim[1] + c1) * g.dim[0] + c0;
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                int a = (int)floorf((vlo[c] - g.lo[c]) * g.qs[c]);
                int b = (int)ceilf((vhi[c] - g.lo[c]) * g.qs[c]);
                vq0[c] = a < 0 ? 0 : (a > 65535 ? 65535 : a);
                vq1[c] = b < 0 ? 0 : (b > 65535 ? 65535 : b);
            }
        }
        const int sy = g.dim[0], sz = g.dim[0] * g.dim[1];
        int ii = 0, jj = 0, kk = 0, s0 = 0, s1 = 0, qc = 0;
        __syncwarp();

        while (true)
        {
            uint4 rec = make_uint4(0xffffffffu, 0u, 0u, 0u);
            if (active)
            {
                while (s0 >= s1)
                {
                    if (kk >= nc[2]) { active = false; break; }
                    int q = qbase + ii + jj * sy + kk * sz;
                    s0 = __ldg(&st[q]); s1 = __ldg(&st[q + 1]);
                    if (++ii >= nc[0]) { ii = 0; if (++jj >= nc[1]) { jj = 0; ++kk; } }
                }
                if (active) rec = __ldg(&items[s0++]);
            }
            if (__ballot_sync(FULL, rec.x != 0xffffffffu) == 0) break;

            int ia = 0, ib = 0, ic = 0;
            bool surv = false;
            if (rec.x != 0xffffffffu)
            {
                int f = (int)rec.x;
                if (!((int)(rec.y >> 16) < vq0[0] || (int)(rec.y & 0xffffu) > vq1[0] ||
                      (int)(rec.z >> 16) < vq0[1] || (int)(rec.z & 0xffffu) > vq1[1] ||
                      (int)(rec.w >> 16) < vq0[2] || (int)(rec.w & 0xffffu) > vq1[2]))
                {
                    ia = __ldg(&face[f]); ib = __ldg(&face[nf + f]); ic = __ldg(&face[2 * nf + f]);
                    surv = !(ia == i || ib == i || ic == i);
                }
            }
            unsigned m = __ballot_sync(FULL, surv);
            if (!m) continue;
            if (surv)
            {
                int r = qc + __popc(m & lmask_lt());
                s.lane[warp][r] = lane;
                s.v[warp][3 * r] = ia; s.v[warp][3 * r + 1] = ib; s.v[warp][3 * r + 2] = ic;
            }
            qc += __popc(m);
            __syncwarp();
            if (qc >= 32)
            {
                wq_drain(s, warp, lane, 32, p0, dp, x, y, nv, sbest, wbase);
                qc -= 32;
                __syncwarp();
                if (lane < qc)
                {
                    s.lane[warp][lane] = s.lane[warp][lane + 32];
                    s.v[warp][3 * lane] = s.v[warp][3 * lane + 96];
                    s.v[warp][3 * lane + 1] = s.v[warp][3 * lane + 97];
                    s.v[warp][3 * lane + 2] = s.v[warp][3 * lane + 98];
                }
                __syncwarp();
            }
        }
        if (qc > 0) wq_drain(s, warp, lane, qc, p0, dp, x, y, nv, sbest, wbase);
        __syncwarp();
        if (i < nv) toi[i] = __int_as_float(sbest[threadIdx.x]);
    }

    class CcdVf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, copy each input array
        // into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   py::array_t<int, py::array::c_style> par_face)
        {
            auto bx = par_x.request(), by = par_y.request(), bf = par_face.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (bf.ndim != 2 || bf.shape[0] != 3)
                throw std::runtime_error("par_face must have shape (3, num_faces)");
            num_faces_ = static_cast<int>(bf.shape[1]);

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_par_face_, sizeof(int) * 3 * num_faces_), "cudaMalloc par_face");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");
            ck(cudaMemcpy(d_par_face_, bf.ptr, sizeof(int) * 3 * num_faces_,
                          cudaMemcpyHostToDevice), "H2D par_face");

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

        ~CcdVf()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_par_face_);
            cudaFree(d_o_toi_);
        }

    public:
        // Evaluator-only: see c_inside_margin.
        void set_inside_margin(float m)
        {
            ck(cudaMemcpyToSymbol(c_inside_margin, &m, sizeof(float)), "set inside margin");
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0, num_faces_ = 0;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Input device buffer, laid out exactly as par_face: int32,
        // (3, num_faces), row-major. compute() may overwrite it.
        int *d_par_face_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            nv_ = num_vertices_;
            nf_ = num_faces_;
            ck(cudaMalloc(&d_items_, (size_t)ITEMCAP * nf_ * sizeof(uint4)), "malloc items");
            ck(cudaMalloc(&d_bb_, 2 * (size_t)nf_ * sizeof(float4)), "malloc bounds");
            ck(cudaMalloc(&d_bnd_, 7 * sizeof(unsigned)), "malloc bounds");
            ck(cudaMallocHost(&h_bnd_, 7 * sizeof(unsigned)), "malloc host bounds");
            cells_ = 0;
            // The grid never has more cells than this (compute() coarsens it if needed).
            size_t mc = 4 * (size_t)nf_ + 4096;
            maxcells_ = (int)(mc > (size_t)0x7ffffff0 ? (size_t)0x7ffffff0 : mc);
            ensure_cells(maxcells_);
        }

        void compute()
        {
            if (nv_ == 0)
                return;
            if (nf_ == 0)
            {
                k_fill1<<<(nv_ + 255) / 256, 256>>>(d_o_toi_, nv_);
                return;
            }
            const int gt = (nf_ + TB - 1) / TB;
            {
                const size_t init = 7 * sizeof(unsigned);
                ck(cudaMemsetAsync(d_bnd_, 0xff, 3 * sizeof(unsigned)), "bnd init lo");
                ck(cudaMemsetAsync(d_bnd_ + 3, 0, 4 * sizeof(unsigned)), "bnd init hi");
                k_faceaabb<<<min((nf_ + 255) / 256, 2048), 256>>>(d_par_x_, d_par_y_, d_par_face_,
                                                                   nv_, nf_, d_bb_, d_bnd_);
                ck(cudaMemcpyAsync(h_bnd_, d_bnd_, init, cudaMemcpyDeviceToHost), "bnd D2H");
                if (!ready_)
                    ck(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming), "event ready");
                ck(cudaEventRecord(ready_), "bnd ready");
                while (cudaEventQuery(ready_) == cudaErrorNotReady) {}
                ck(cudaGetLastError(), "bnd spin");
                float cell = CELLMUL * unford(h_bnd_[6]);
                if (!(cell > 0.f)) cell = 1.f;
                float hi[3];
                for (int c = 0; c < 3; ++c)
                {
                    g_.lo[c] = unford(h_bnd_[c]) - 1e-4f;
                    hi[c] = unford(h_bnd_[3 + c]);
                }
                // Coarsen to at most maxcells_ cells, and at most 2^19 per axis: that keeps the
                // rounding of a cell coordinate below 1/16 cell, so a box still spans at most
                // ITEMSPAN cells per axis.
                const float maxdim = 524288.f;
                float fd[3];
                for (;;)
                {
                    float prod = 1.f, big = 0.f;
                    for (int c = 0; c < 3; ++c)
                    {
                        fd[c] = floorf((hi[c] - g_.lo[c]) / cell) + 1.f;
                        prod *= fd[c];
                        big = fmaxf(big, fd[c]);
                    }
                    if (prod <= (float)maxcells_ && big <= maxdim) break;
                    cell *= 1.01f * fmaxf(cbrtf(prod / (float)maxcells_), big / maxdim);
                }
                long long tot = 1;
                for (int c = 0; c < 3; ++c)
                {
                    g_.dim[c] = (int)fd[c];
                    g_.qs[c] = 65024.f / (g_.dim[c] * cell);
                    tot *= g_.dim[c];
                }
                g_.inv = 1.f / cell;
                g_.ncell = (int)tot;
            }
            ensure_cells(g_.ncell);
            ck(cudaMemsetAsync(d_cnt_, 0, ((size_t)g_.ncell + 1) * sizeof(int)), "clear cnt");
            ck(cudaMemsetAsync(d_fill_, 0, (size_t)g_.ncell * sizeof(int)), "clear fill");
            k_cellcount<<<gt, TB>>>(d_bb_, nf_, g_, d_cnt_);
            {
                size_t b = cub_;
                ck(cub::DeviceScan::InclusiveSum(d_tmp_, b, d_cnt_, d_st_, g_.ncell + 1), "scan");
            }
            k_cellfill<<<gt, TB>>>(d_bb_, nf_, g_, d_st_, d_fill_, d_items_);
            k_queryw<<<(nv_ + QTB - 1) / QTB, QTB>>>(d_par_x_, d_par_y_, d_par_face_,
                                                    d_st_, d_items_, nv_, nf_, g_, d_o_toi_);
        }

        void release()
        {
            for (void **p : {(void **)&d_bb_, (void **)&d_cnt_, (void **)&d_st_,
                             (void **)&d_fill_, (void **)&d_tmp_, (void **)&d_items_,
                             (void **)&d_bnd_})
                if (*p) { cudaFree(*p); *p = nullptr; }
            if (h_bnd_) { cudaFreeHost(h_bnd_); h_bnd_ = nullptr; }
            if (ready_) { cudaEventDestroy(ready_); ready_ = nullptr; }
            cells_ = 0;
        }

        // Sizes the cell arrays (cudaMalloc plus a CUB size query, which launches nothing).
        void ensure_cells(int n)
        {
            if (n <= cells_) return;
            for (void **p : {(void **)&d_cnt_, (void **)&d_st_, (void **)&d_fill_, (void **)&d_tmp_})
                if (*p) { cudaFree(*p); *p = nullptr; }
            cells_ = n;
            ck(cudaMalloc(&d_cnt_, ((size_t)cells_ + 1) * sizeof(int)), "malloc cnt");
            ck(cudaMalloc(&d_st_, ((size_t)cells_ + 1) * sizeof(int)), "malloc start");
            ck(cudaMalloc(&d_fill_, (size_t)cells_ * sizeof(int)), "malloc fill");
            size_t b = 0;
            cub::DeviceScan::InclusiveSum(nullptr, b, (const int *)nullptr, (int *)nullptr, cells_ + 1);
            cub_ = b;
            ck(cudaMalloc(&d_tmp_, cub_), "malloc cub temp");
        }

        int nv_ = 0, nf_ = 0, cells_ = 0, maxcells_ = 0;
        cudaEvent_t ready_ = nullptr;
        G g_{}; size_t cub_ = 0;
        int *d_cnt_ = nullptr, *d_st_ = nullptr, *d_fill_ = nullptr;
        uint4 *d_items_ = nullptr;
        float4 *d_bb_ = nullptr;
        void *d_tmp_ = nullptr;
        unsigned *d_bnd_ = nullptr, *h_bnd_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(ccd_vf_ref, m)
{
    m.doc() = "pybind11 + CUDA: vertex-face continuous collision detection for cloth";

    py::class_<ref_impl::CcdVf>(m, "CcdVf")
        .def(py::init<>())
        .def("input", &ref_impl::CcdVf::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_face"),
             "Input the start and end vertex positions and the triangle "
             "indices, copy the arrays to the device and allocate.")
        .def("exec", &ref_impl::CcdVf::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("set_inside_margin", &ref_impl::CcdVf::set_inside_margin, py::arg("margin"),
             "Evaluator-only: loosen (> 0) or tighten (< 0) the inside test by margin.")
        .def("output", &ref_impl::CcdVf::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
