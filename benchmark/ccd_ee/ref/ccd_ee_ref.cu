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

    // Finds, for every edge of a cloth, the earliest time during the step at
    // which it crosses another edge of the same mesh. Every vertex travels in a
    // straight line from its start position to its proposed end position over a
    // step of duration 1, so the signed volume of the tetrahedron spanned by two
    // edges' four endpoints is a cubic in time, and a crossing is a root of it
    // at which the two edges' lines meet inside both segments. The cubic, the
    // procedure that locates its roots, the inside test and the pairs that are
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
    //
    // --- the query ---------------------------------------------------------
    // For edges (p0, p1) and (q0, q1), with A = p1 - p0, B = q1 - q0 and
    // C = q0 - p0 each linear in t, the cubic f(t) = C . (A x B) has
    //
    //   k0 = A0 x B0,  k1 = A0 x dB + dA x B0,  k2 = dA x dB
    //   c0 = C0 . k0,  c1 = C0 . k1 + dC . k0
    //   c2 = C0 . k2 + dC . k1,  c3 = dC . k2
    //
    // Its roots in [0, 1] are taken in increasing order, isolated by the roots
    // of the derivative and then located by exactly thirty bisections, and the
    // first one at which the two lines meet within both segments -- s and u both
    // between 0 and 1 -- is the pair's time of impact. A crossing that fails
    // that test does not end the search. Two edges sharing a vertex are never
    // tested against each other, and the coefficients do not depend on which
    // edge is written first, so a pair has one time of impact belonging to both.
    //
    // An edge sweeps the surface between its two poses during the step, so it is
    // not where it starts; and both sides of the query are the same kind of
    // object, so every pair is found twice unless something is done about it.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_edges,), in the same edge order as the
    // input, holding the earliest time of impact of each edge with any other.
    // An edge that crosses nothing reports 1, the end of the step. Nothing is
    // written to disk: the caller supplies the destination array and output()
    // fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Threads per block of every kernel.
    constexpr int TB = 128;
    // Edges of a cell staged in shared memory at a time by the cell query.
    constexpr int CAP = 160;
    // Grid cell size as a multiple of the largest per-axis extent of an edge's swept box:
    // every box then covers at most two cells per axis.
    constexpr float CELLMUL = 1.30f;
    // A cell item holds its edge index in the low 29 bits and, in the top 3, whether the cell
    // is the lowest one the edge's box covers along x, y, z.
    constexpr unsigned EMASK = (1u << 29) - 1u;

    // Uniform grid over the swept boxes, plus the scale of the 16-bit quantized boxes.
    struct G { float lo[3], inv, qs; int dim[3], ncell; };
    __device__ __forceinline__ int cidx(int i, int j, int k, G g)
    { return (k * g.dim[1] + j) * g.dim[0] + i; }
    __device__ __forceinline__ int clampi(int a, int n) { return a < 0 ? 0 : (a >= n ? n - 1 : a); }

    // Order-preserving float <-> unsigned map, for atomicMin/atomicMax on floats.
    __device__ __forceinline__ unsigned ford(float f)
    { unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
    static inline float unford(unsigned u)
    { unsigned v = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u; float f; memcpy(&f, &v, 4); return f; }

    // Evaluator-only widening (> 0) or narrowing (< 0) of the inside test; 0 is the
    // specified test.
    __constant__ float c_inside_margin = 0.0f;

    __device__ __forceinline__ float cub_f(float c0, float c1, float c2, float c3, float t)
    {
        return c0 + t * (c1 + t * (c2 + t * c3));
    }

    // Time of impact of edge (p, a) against edge (b, c), each vertex given by its start
    // position and its displacement over the step; 2 if the pair has no impact.
    __device__ float pair_toi(float3 p0, float3 dp, float3 a0, float3 da,
                              float3 b0, float3 db, float3 c0v, float3 dc)
    {
        float3 A0 = make_float3(a0.x - p0.x, a0.y - p0.y, a0.z - p0.z);
        float3 dA = make_float3(da.x - dp.x, da.y - dp.y, da.z - dp.z);
        float3 B0 = make_float3(c0v.x - b0.x, c0v.y - b0.y, c0v.z - b0.z);
        float3 dB = make_float3(dc.x - db.x, dc.y - db.y, dc.z - db.z);
        float3 C0 = make_float3(b0.x - p0.x, b0.y - p0.y, b0.z - p0.z);
        float3 dC = make_float3(db.x - dp.x, db.y - dp.y, db.z - dp.z);

        float3 k0 = make_float3(A0.y * B0.z - A0.z * B0.y, A0.z * B0.x - A0.x * B0.z,
                                A0.x * B0.y - A0.y * B0.x);
        float3 u1 = make_float3(A0.y * dB.z - A0.z * dB.y, A0.z * dB.x - A0.x * dB.z,
                                A0.x * dB.y - A0.y * dB.x);
        float3 u2 = make_float3(dA.y * B0.z - dA.z * B0.y, dA.z * B0.x - dA.x * B0.z,
                                dA.x * B0.y - dA.y * B0.x);
        float3 k1 = make_float3(u1.x + u2.x, u1.y + u2.y, u1.z + u2.z);
        float3 k2 = make_float3(dA.y * dB.z - dA.z * dB.y, dA.z * dB.x - dA.x * dB.z,
                                dA.x * dB.y - dA.y * dB.x);

        float e0 = C0.x * k0.x + C0.y * k0.y + C0.z * k0.z;
        float e1 = C0.x * k1.x + C0.y * k1.y + C0.z * k1.z + dC.x * k0.x + dC.y * k0.y + dC.z * k0.z;
        float e2 = C0.x * k2.x + C0.y * k2.y + C0.z * k2.z + dC.x * k1.x + dC.y * k1.y + dC.z * k1.z;
        float e3 = dC.x * k2.x + dC.y * k2.y + dC.z * k2.z;

        // Split points: the roots of f' strictly inside (0, 1), sorted; unused ones are 1.
        float t1 = 1.f, t2 = 1.f;
        if (e3 == 0.f)
        {
            if (e2 != 0.f)
            {
                float r = -e1 / (2.f * e2);
                if (r > 0.f && r < 1.f) t1 = r;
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
                float r2 = (q != 0.f) ? e1 / q : 0.f;
                bool o1 = (r1 > 0.f && r1 < 1.f);
                bool o2 = (q != 0.f) && (r2 > 0.f && r2 < 1.f);
                if (o1 & o2) { t1 = fminf(r1, r2); t2 = fmaxf(r1, r2); }
                else if (o1) t1 = r1;
                else if (o2) t1 = r2;
            }
        }

        // Sub-intervals [0,t1], [t1,t2], [t2,1] in order; empty ones are skipped.
        float lo = 0.f, hi = t1, n1 = t2, n2 = 1.f;
#pragma unroll 1
        for (int s_ = 0; s_ < 3; ++s_, lo = hi, hi = n1, n1 = n2)
        {
            if (hi <= lo) continue;
            float flo = cub_f(e0, e1, e2, e3, lo), fhi = cub_f(e0, e1, e2, e3, hi);
            float root;
            if (flo == 0.f) root = lo;
            else if (fhi == 0.f) root = hi;
            else if ((flo > 0.f) == (fhi > 0.f)) continue;
            else
            {
                // 30 bisection steps: a midpoint replaces L only when f there has the same
                // (nonzero) sign as f(lo); otherwise, a zero included, it replaces H.
                float L = lo, H = hi;
                const float sg = flo > 0.f ? 1.f : -1.f;
                for (int it = 0; it < 30; ++it)
                {
                    float m = 0.5f * (L + H);
                    float fm = cub_f(e0, e1, e2, e3, m);
                    if (fm * sg > 0.f) L = m;
                    else H = m;
                }
                root = 0.5f * (L + H);
            }
            // Inside test at the crossing.
            float t = root;
            float3 A = make_float3(A0.x + t * dA.x, A0.y + t * dA.y, A0.z + t * dA.z);
            float3 B = make_float3(B0.x + t * dB.x, B0.y + t * dB.y, B0.z + t * dB.z);
            float3 C = make_float3(C0.x + t * dC.x, C0.y + t * dC.y, C0.z + t * dC.z);
            float3 nn = make_float3(A.y * B.z - A.z * B.y, A.z * B.x - A.x * B.z,
                                    A.x * B.y - A.y * B.x);
            float d = nn.x * nn.x + nn.y * nn.y + nn.z * nn.z;
            if (d == 0.f) continue;
            float sp_ = ((C.y * B.z - C.z * B.y) * nn.x + (C.z * B.x - C.x * B.z) * nn.y
                         + (C.x * B.y - C.y * B.x) * nn.z) / d;
            float up_ = ((C.y * A.z - C.z * A.y) * nn.x + (C.z * A.x - C.x * A.z) * nn.y
                         + (C.x * A.y - C.y * A.x) * nn.z) / d;
            if (sp_ >= -c_inside_margin && sp_ <= 1.f + c_inside_margin && up_ >= -c_inside_margin
                && up_ <= 1.f + c_inside_margin) return t;
        }
        return 2.f;
    }

    // Per edge: endpoint pair, swept box (hull of both endpoints at start and end), toi = 1;
    // globally: the bounds of all boxes and the largest per-axis box extent.
    __global__ void k_edgeaabb(const float *__restrict__ x, const float *__restrict__ y,
                              const int *__restrict__ edge, int nv, int ne,
                              float4 *__restrict__ box, int2 *__restrict__ ep,
                              float *__restrict__ toi, unsigned *__restrict__ b)
    {
        unsigned rlo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
        unsigned rhi[4] = {0u, 0u, 0u, 0u};
        for (int f = blockIdx.x * blockDim.x + threadIdx.x; f < ne; f += gridDim.x * blockDim.x)
        {
            ep[f] = make_int2(__ldg(&edge[f]), __ldg(&edge[(size_t)ne + f]));
            toi[f] = 1.f;
            float lo[3], hi[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) { lo[c] = 1e30f; hi[c] = -1e30f; }
#pragma unroll
            for (int k = 0; k < 2; ++k)
            {
                int v = __ldg(&edge[(size_t)k * ne + f]);
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    float xa = __ldg(&x[(size_t)c * nv + v]), ya = __ldg(&y[(size_t)c * nv + v]);
                    lo[c] = fminf(lo[c], fminf(xa, ya));
                    hi[c] = fmaxf(hi[c], fmaxf(xa, ya));
                }
            }
            box[2 * (size_t)f] = make_float4(lo[0], lo[1], lo[2], 0.f);
            box[2 * (size_t)f + 1] = make_float4(hi[0], hi[1], hi[2], 0.f);
            float ext = 0.f;
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                rlo[c] = min(rlo[c], ford(lo[c]));
                rhi[c] = max(rhi[c], ford(hi[c]));
                ext = fmaxf(ext, hi[c] - lo[c]);
            }
            rhi[3] = max(rhi[3], ford(ext));
        }

        __shared__ unsigned sm[7 * 32];
        unsigned mask = 0xffffffffu;
#pragma unroll
        for (int off = 16; off; off >>= 1)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                rlo[c] = min(rlo[c], __shfl_down_sync(mask, rlo[c], off));
                rhi[c] = max(rhi[c], __shfl_down_sync(mask, rhi[c], off));
            }
            rhi[3] = max(rhi[3], __shfl_down_sync(mask, rhi[3], off));
        }
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
        if (lane == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c) { sm[c * 32 + warp] = rlo[c]; sm[(3 + c) * 32 + warp] = rhi[c]; }
            sm[6 * 32 + warp] = rhi[3];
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

    // Vertex i packed as (start, displacement), two float4 each.
    __global__ void k_vpack(const float *__restrict__ x, const float *__restrict__ y,
                            int nv, float4 *__restrict__ vp)
    {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        if (v >= nv) return;
        float x0 = __ldg(&x[v]), x1 = __ldg(&x[nv + v]), x2 = __ldg(&x[2 * nv + v]);
        float y0 = __ldg(&y[v]), y1 = __ldg(&y[nv + v]), y2 = __ldg(&y[2 * nv + v]);
        vp[2 * (size_t)v] = make_float4(x0, x1, x2, 0.f);
        vp[2 * (size_t)v + 1] = make_float4(y0 - x0, y1 - x1, y2 - x2, 0.f);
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

    // Conservative 16-bit quantization of a box (floor the low corner, ceil the high one).
    __device__ __forceinline__ unsigned qlo(float v, float o, float s)
    { float q = floorf((v - o) * s); return (unsigned)fminf(65535.f, fmaxf(0.f, q)); }
    __device__ __forceinline__ unsigned qhi(float v, float o, float s)
    { float q = ceilf((v - o) * s); return (unsigned)fminf(65535.f, fmaxf(0.f, q)); }

    __device__ __forceinline__ uint4 qpack(float4 L, float4 H, G g)
    {
        unsigned a0 = qlo(L.x, g.lo[0], g.qs), a1 = qlo(L.y, g.lo[1], g.qs), a2 = qlo(L.z, g.lo[2], g.qs);
        unsigned b0 = qhi(H.x, g.lo[0], g.qs), b1 = qhi(H.y, g.lo[1], g.qs), b2 = qhi(H.z, g.lo[2], g.qs);
        return make_uint4(a0 | (a1 << 16), a2 | (b0 << 16), b1 | (b2 << 16), 0u);
    }

    // Cell (i, j, k) and its index for slot s of the cell range a0..a1. The count and fill
    // kernels walk the slots of a warp's edges in lockstep, so that lanes landing on the same
    // cell share one warp-aggregated atomic.
    __device__ __forceinline__ int slot_cell(int s, const int *a0, const int *a1, G g,
                                             int *i, int *j, int *k)
    {
        int nx = a1[0] - a0[0] + 1, ny = a1[1] - a0[1] + 1;
        *i = a0[0] + s % nx;
        *j = a0[1] + (s / nx) % ny;
        *k = a0[2] + s / (nx * ny);
        return cidx(*i, *j, *k, g);
    }

    // Each edge is counted in every cell its box overlaps.
    __global__ void k_cellcount(const float4 *__restrict__ box, int ne, G g, int *__restrict__ cnt)
    {
        int f = blockIdx.x * blockDim.x + threadIdx.x;
        int a0[3] = {0, 0, 0}, a1[3] = {-1, -1, -1}, n = 0;
        if (f < ne)
        {
            cellrange(box[2 * (size_t)f], box[2 * (size_t)f + 1], g, a0, a1);
            n = (a1[0] - a0[0] + 1) * (a1[1] - a0[1] + 1) * (a1[2] - a0[2] + 1);
        }
        const int lane = threadIdx.x & 31;
        for (int s = 0; __any_sync(0xffffffffu, s < n); ++s)
        {
            int i, j, k, q = -1;
            if (s < n) q = slot_cell(s, a0, a1, g, &i, &j, &k);
            unsigned peers = __match_any_sync(0xffffffffu, q);
            if (q >= 0 && lane == __ffs(peers) - 1) atomicAdd(&cnt[q + 1], __popc(peers));
        }
    }

    // Cell items: (edge | ownership bits, quantized box) in every overlapped cell.
    __global__ void k_cellfill(const float4 *__restrict__ box,
                              int ne, G g, const int *__restrict__ st, int *__restrict__ fill,
                              uint4 *__restrict__ items4)
    {
        int f = blockIdx.x * blockDim.x + threadIdx.x;
        int a0[3] = {0, 0, 0}, a1[3] = {-1, -1, -1}, n = 0;
        uint4 qb = make_uint4(0u, 0u, 0u, 0u);
        if (f < ne)
        {
            float4 L = box[2 * (size_t)f], H = box[2 * (size_t)f + 1];
            qb = qpack(L, H, g);
            cellrange(L, H, g, a0, a1);
            n = (a1[0] - a0[0] + 1) * (a1[1] - a0[1] + 1) * (a1[2] - a0[2] + 1);
        }
        const int lane = threadIdx.x & 31;
        for (int s = 0; __any_sync(0xffffffffu, s < n); ++s)
        {
            int i = 0, j = 0, k = 0, q = -1;
            if (s < n) q = slot_cell(s, a0, a1, g, &i, &j, &k);
            unsigned peers = __match_any_sync(0xffffffffu, q);
            int leader = __ffs(peers) - 1;
            int base = 0;
            if (q >= 0 && lane == leader) base = atomicAdd(&fill[q], __popc(peers));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (q >= 0)
            {
                int d = __ldg(&st[q]) + base + __popc(peers & ((1u << lane) - 1u));
                unsigned own = (i == a0[0] ? 1u : 0u) | (j == a0[1] ? 2u : 0u) | (k == a0[2] ? 4u : 0u);
                items4[d] = make_uint4((unsigned)f | (own << 29), qb.x, qb.y, qb.z);
            }
        }
    }

    __device__ __forceinline__ float3 f3(float4 v) { return make_float3(v.x, v.y, v.z); }

    __device__ __forceinline__ float ee_solve2(const float4 *__restrict__ vp,
                                               int a0, int a1, int b0, int b1)
    {
        float4 pa = __ldg(&vp[2 * (size_t)a0]), da = __ldg(&vp[2 * (size_t)a0 + 1]);
        float4 pb = __ldg(&vp[2 * (size_t)a1]), db = __ldg(&vp[2 * (size_t)a1 + 1]);
        float4 pc = __ldg(&vp[2 * (size_t)b0]), dc = __ldg(&vp[2 * (size_t)b0 + 1]);
        float4 pd = __ldg(&vp[2 * (size_t)b1]), dd = __ldg(&vp[2 * (size_t)b1 + 1]);
        return pair_toi(f3(pa), f3(da), f3(pb), f3(db), f3(pc), f3(dc), f3(pd), f3(dd));
    }

    // All pairs between tile A and tile B of one cell (the upper triangle when they are the
    // same tile). Each warp takes rows of A; lanes sweep B, reject by quantized box and shared
    // vertex, and push survivors into a per-warp queue that is solved 32 at a time. A pair that
    // shares several cells is solved in each; the atomicMin makes that harmless.
    __device__ __forceinline__ void cell_tile(
        const uint4 *__restrict__ sitA, const int4 *__restrict__ sedA, int na,
        const uint4 *__restrict__ sitB, const int4 *__restrict__ sedB, int nb,
        bool same, int *q, int lane, int warpid, int nwarps,
        const float4 *__restrict__ vp, float *__restrict__ toi)
    {
        const unsigned FULL = 0xffffffffu;
        int qn = 0;
        for (int a = warpid; a < na; a += nwarps)
        {
            uint4 ia = sitA[a];
            int4 ea = sedA[a];
            unsigned al0 = ia.y & 0xffffu, al1 = ia.y >> 16, al2 = ia.z & 0xffffu;
            unsigned ah0 = ia.z >> 16, ah1 = ia.w & 0xffffu, ah2 = ia.w >> 16;
            int e0 = ea.y, e1 = ea.z;
            unsigned aown = ia.x >> 29;
            int b0 = same ? a + 1 : 0;
            for (int base = b0; base < nb; base += 32)
            {
                int b = base + lane;
                int pk = -1;
                if (b < nb)
                {
                    uint4 ib = sitB[b];
                    bool ok = ((aown | (ib.x >> 29)) == 7u);
                    ok = ok && !((ib.z >> 16) < al0 || (ib.y & 0xffffu) > ah0);
                    ok = ok && !((ib.w & 0xffffu) < al1 || (ib.y >> 16) > ah1);
                    ok = ok && !((ib.w >> 16) < al2 || (ib.z & 0xffffu) > ah2);
                    if (ok)
                    {
                        int4 eb = sedB[b];
                        if (!(eb.y == e0 || eb.y == e1 || eb.z == e0 || eb.z == e1))
                            pk = (a << 16) | b;
                    }
                }
                unsigned m = __ballot_sync(FULL, pk >= 0);
                int r = __popc(m & ((1u << lane) - 1u));
                if (pk >= 0) q[qn + r] = pk;
                qn += __popc(m);
                __syncwarp();
                if (qn >= 32)
                {
                    int p = q[qn - 32 + lane];
                    int4 ra = sedA[p >> 16], rb = sedB[p & 0xffff];
                    if (ra.x > rb.x) { int4 sw = ra; ra = rb; rb = sw; }
                    float t = ee_solve2(vp, ra.y, ra.z, rb.y, rb.z);
                    if (t < 1.f)
                    {
                        atomicMin((int *)&toi[ra.x], __float_as_int(t));
                        atomicMin((int *)&toi[rb.x], __float_as_int(t));
                    }
                    qn -= 32;
                    __syncwarp();
                }
            }
        }
        if (lane < qn)
        {
            int p = q[lane];
            int4 ra = sedA[p >> 16], rb = sedB[p & 0xffff];
            if (ra.x > rb.x) { int4 sw = ra; ra = rb; rb = sw; }
            float t = ee_solve2(vp, ra.y, ra.z, rb.y, rb.z);
            if (t < 1.f)
            {
                atomicMin((int *)&toi[ra.x], __float_as_int(t));
                atomicMin((int *)&toi[rb.x], __float_as_int(t));
            }
        }
        __syncwarp();
    }

    // One block per grid cell: every pair of the cell's edges, tiled CAP edges at a time.
    __global__ __maxnreg__(96) void k_query_c(
        const uint4 *__restrict__ items4, const int *__restrict__ st,
        const int2 *__restrict__ ep, const float4 *__restrict__ vp, float *__restrict__ toi)
    {
        int c = blockIdx.x;
        int lo = __ldg(&st[c]), hi = __ldg(&st[c + 1]);
        int n = hi - lo;
        if (n < 2) return;

        const int nwarps = blockDim.x >> 5;
        const int lane = threadIdx.x & 31;
        const int warpid = threadIdx.x >> 5;

        extern __shared__ char smem[];
        uint4 *sitA = (uint4 *)smem;
        uint4 *sitB = sitA + CAP;
        int4 *sedA = (int4 *)(sitB + CAP);
        int4 *sedB = sedA + CAP;
        int *q = (int *)(sedB + CAP) + warpid * 64;

        for (int A = 0; A < n; A += CAP)
        {
            int na = min(CAP, n - A);
            __syncthreads();
            for (int t = threadIdx.x; t < na; t += blockDim.x)
            {
                uint4 it = __ldg(&items4[lo + A + t]);
                int2 e = __ldg(&ep[it.x & EMASK]);
                sitA[t] = it;
                sedA[t] = make_int4((int)(it.x & EMASK), e.x, e.y, 0);
            }
            __syncthreads();
            cell_tile(sitA, sedA, na, sitA, sedA, na, true, q, lane, warpid, nwarps, vp, toi);
            for (int B = A + CAP; B < n; B += CAP)
            {
                int nb = min(CAP, n - B);
                __syncthreads();
                for (int t = threadIdx.x; t < nb; t += blockDim.x)
                {
                    uint4 it = __ldg(&items4[lo + B + t]);
                    int2 e = __ldg(&ep[it.x & EMASK]);
                    sitB[t] = it;
                    sedB[t] = make_int4((int)(it.x & EMASK), e.x, e.y, 0);
                }
                __syncthreads();
                cell_tile(sitA, sedA, na, sitB, sedB, nb, false, q, lane, warpid, nwarps, vp, toi);
            }
        }
    }

    class CcdEe
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, copy each input array
        // into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   py::array_t<int, py::array::c_style> par_edge)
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

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_par_edge_, sizeof(int) * 2 * num_edges_), "cudaMalloc par_edge");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_edges_), "cudaMalloc o_toi");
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
        // array of shape (num_edges,).
        void output(py::array_t<float, py::array::c_style> o_toi)
        {
            auto bt = o_toi.request();
            if (bt.ndim != 1 || bt.shape[0] != num_edges_)
                throw std::runtime_error("o_toi must have shape (num_edges,)");
            ck(cudaMemcpy(bt.ptr, d_o_toi_, sizeof(float) * num_edges_,
                          cudaMemcpyDeviceToHost), "D2H o_toi");
        }

        ~CcdEe()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_par_edge_);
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
        int num_vertices_ = 0, num_edges_ = 0;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Input device buffer, laid out exactly as par_edge: int32,
        // (2, num_edges), row-major. compute() may overwrite it.
        int *d_par_edge_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_edges,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            nv_ = num_vertices_;
            ne_ = num_edges_;
            if (ne_ <= 0) return;
            if (ne_ >= (1 << 28))
                throw std::runtime_error("ccd_ee: too many edges for the cell item encoding");
            ck(cudaMalloc(&d_box_, 2 * (size_t)ne_ * sizeof(float4)), "malloc box");
            ck(cudaMalloc(&d_ep_, (size_t)ne_ * sizeof(int2)), "malloc endpoints");
            ck(cudaMalloc(&d_vp_, 2 * (size_t)nv_ * sizeof(float4)), "malloc vertex pack");
            ck(cudaMalloc(&d_bnd_, 7 * sizeof(unsigned)), "malloc bounds");
            ck(cudaMallocHost(&h_bnd_, 7 * sizeof(unsigned)), "malloc host bounds");
            // The grid never has more cells than this (compute() coarsens it if needed).
            size_t mc = 4 * (size_t)ne_ + 4096;
            maxcells_ = (int)(mc > (size_t)0x7ffffff0 ? (size_t)0x7ffffff0 : mc);
            ensure_cells(maxcells_);
            // A box spans at most two cells per axis (the cell is at least CELLMUL > 1 times
            // the largest box extent), so an edge lies in at most 8 cells.
            ck(cudaMalloc(&d_items4_, 8 * (size_t)ne_ * sizeof(uint4)), "malloc items");
        }

        void compute()
        {
            if (ne_ <= 0) return;
            const int gv = (nv_ + TB - 1) / TB, gt = (ne_ + TB - 1) / TB;
            {
                unsigned init[7] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0u, 0u, 0u, 0u};
                ck(cudaMemcpyAsync(d_bnd_, init, sizeof(init), cudaMemcpyHostToDevice), "bnd init");
            }
            k_edgeaabb<<<min(gt, 1024), TB>>>(d_par_x_, d_par_y_, d_par_edge_, nv_, ne_, d_box_, d_ep_,
                                              d_o_toi_, d_bnd_);
            k_vpack<<<gv, TB>>>(d_par_x_, d_par_y_, nv_, d_vp_);

            // Grid from the bounds of the swept boxes: cell = CELLMUL x largest box extent,
            // coarsened if that would exceed maxcells_ cells in all or 2^19 along an axis.
            {
                ck(cudaMemcpyAsync(h_bnd_, d_bnd_, 7 * sizeof(unsigned), cudaMemcpyDeviceToHost), "bnd D2H");
                ck(cudaStreamSynchronize(0), "bnd sync");
                float cell = CELLMUL * unford(h_bnd_[6]);
                if (!(cell > 0.f)) cell = 1.f;
                float lo[3], hi[3];
                for (int c = 0; c < 3; ++c)
                {
                    lo[c] = unford(h_bnd_[c]);
                    hi[c] = unford(h_bnd_[3 + c]);
                    g_.lo[c] = lo[c] - 1e-4f;
                }
                // At most 2^19 cells per axis keeps the rounding of a cell coordinate below
                // 1/16 of a cell, so a box still spans at most two cells per axis.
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
                    tot *= g_.dim[c];
                }
                float span = 0.f;
                for (int c = 0; c < 3; ++c)
                    span = fmaxf(span, hi[c] - g_.lo[c]);
                g_.qs = span > 0.f ? 65534.f / span : 1.f;
                g_.inv = 1.f / cell;
                g_.ncell = (int)tot;
            }
            ensure_cells(g_.ncell);
            ck(cudaMemsetAsync(d_cnt_, 0, ((size_t)g_.ncell + 1) * sizeof(int)), "clear cnt");
            ck(cudaMemsetAsync(d_fill_, 0, (size_t)g_.ncell * sizeof(int)), "clear fill");
            k_cellcount<<<gt, TB>>>(d_box_, ne_, g_, d_cnt_);
            {
                size_t b = cub_;
                ck(cub::DeviceScan::InclusiveSum(d_tmp_, b, d_cnt_, d_st_, g_.ncell + 1), "scan");
            }
            k_cellfill<<<gt, TB>>>(d_box_, ne_, g_, d_st_, d_fill_, d_items4_);
            {
                size_t sh = 2 * (size_t)CAP * sizeof(uint4) + 2 * (size_t)CAP * sizeof(int4)
                            + (size_t)(TB / 32) * 64 * sizeof(int);
                k_query_c<<<g_.ncell, TB, sh>>>(d_items4_, d_st_, d_ep_, d_vp_, d_o_toi_);
            }
        }

        void release()
        {
            for (void **p : {(void **)&d_box_, (void **)&d_ep_, (void **)&d_items4_, (void **)&d_vp_,
                             (void **)&d_cnt_, (void **)&d_st_, (void **)&d_fill_, (void **)&d_tmp_,
                             (void **)&d_bnd_})
                if (*p) { cudaFree(*p); *p = nullptr; }
            if (h_bnd_) { cudaFreeHost(h_bnd_); h_bnd_ = nullptr; }
            cells_ = 0;
        }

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
            // Size query only: a null temporary buffer launches nothing.
            cub::DeviceScan::InclusiveSum(nullptr, b, (const int *)nullptr, (int *)nullptr, cells_ + 1);
            cub_ = b;
            ck(cudaMalloc(&d_tmp_, cub_), "malloc cub temp");
        }

        int nv_ = 0, ne_ = 0, cells_ = 0, maxcells_ = 0;
        G g_{};
        size_t cub_ = 0;
        int *d_cnt_ = nullptr, *d_st_ = nullptr, *d_fill_ = nullptr;
        int2 *d_ep_ = nullptr;
        uint4 *d_items4_ = nullptr;
        float4 *d_vp_ = nullptr;
        float4 *d_box_ = nullptr;
        void *d_tmp_ = nullptr;
        unsigned *d_bnd_ = nullptr, *h_bnd_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(ccd_ee_ref, m)
{
    m.doc() = "pybind11 + CUDA: edge-edge continuous collision detection for cloth";

    py::class_<ref_impl::CcdEe>(m, "CcdEe")
        .def(py::init<>())
        .def("input", &ref_impl::CcdEe::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_edge"),
             "Input the start and end vertex positions and the edge endpoints,"
             " copy the arrays to the device and allocate.")
        .def("exec", &ref_impl::CcdEe::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("set_inside_margin", &ref_impl::CcdEe::set_inside_margin, py::arg("margin"),
             "Evaluator-only: loosen (> 0) or tighten (< 0) the inside test by margin.")
        .def("output", &ref_impl::CcdEe::output,
             py::arg("o_toi"),
             "Output the per-edge earliest time of impact back into a numpy "
             "array of shape (num_edges,).");
}
