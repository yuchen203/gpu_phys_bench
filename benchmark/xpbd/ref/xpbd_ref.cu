#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <climits>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Layout of the solve. Particles are renumbered by grid cell so that fabric
    // and contact neighbours sit close in memory. The iteration kernel owns IB
    // consecutive (sorted) particles per block and accumulates their
    // corrections in shared memory.
    //
    // Springs: every spring is emitted once for each owning block it touches
    // (once if both ends share a block, twice otherwise) as a record keyed by
    // the owner's group of GSZ particles, and the records are sorted by that
    // key. A record holds the owner's slot within its group, the partner index
    // (or, for a same-block spring, the partner's block slot plus SFLAG) and
    // the rest length -- as a DBITS-bit code into a small table of distinct
    // rest lengths when that fits (32-bit record), else the raw bits (64-bit).
    //
    // Contacts: each particle keeps the list of its contact partners (so every
    // pair is stored once per side and both sides evolve identical lambdas),
    // laid out per block as IB+1 offsets into one entry array. A fast pass
    // stages up to PAIRCAP partners per particle in shared memory; a particle
    // with more makes compute() rebuild the lists with an exact count-then-fill
    // pass, growing the storage if needed.
    static const int IB = 128;
    static const int GB = 5;
    static const int GSZ = 1 << GB;
    static const int NBK = IB >> GB;
    static_assert(NBK >= 1 && (IB & (IB - 1)) == 0, "IB must be a power of two >= GSZ");
    static const int PAIRCAP = 16;
    static const int U = 3;
    static const int DBITS = 5;
    static const int DCAP = 1 << DBITS;
    static const int PBITS = 32 - GB - DBITS - 1;
    static const unsigned SFLAG = 1u << 31;
    static const unsigned DEMPTY = 0xffffffffu;
    static const int VB = 256;
    static const int RB = 256;
    static const int RG = 512;
    static const int NCELL_MAX = 1 << 23;
    static const size_t L2MAX = (size_t)48 << 20;

    // status words: contact count, spring record count, contact overflow flag,
    // rest-table overflow flag
    enum { ST_CONTACTS = 0, ST_SPRINGS = 1, ST_COVER = 2, ST_ROVER = 3, ST_N = 4 };

    static inline float host_unord(unsigned u)
    {
        unsigned i = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        float f;
        std::memcpy(&f, &i, sizeof(f));
        return f;
    }

    struct Grid
    {
        float lo[3];
        float inv;
        int dim[3];
        int ncell;
    };

    // order-preserving float <-> unsigned map, for the atomic bounding box
    __device__ __forceinline__ unsigned ford(float f)
    {
        unsigned i = __float_as_uint(f);
        return (i & 0x80000000u) ? ~i : (i | 0x80000000u);
    }

    __global__ void k_bbox(const float *__restrict__ px, int n, unsigned *bb)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float q[3] = {px[i], px[n + i], px[2 * n + i]};
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                unsigned u = ford(q[c]);
                lo[c] = min(lo[c], u); hi[c] = max(hi[c], u);
            }
        }
        __shared__ unsigned sl[3][RB / 32], sh[3][RB / 32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            unsigned a = lo[c], b = hi[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                a = min(a, __shfl_down_sync(0xffffffffu, a, off));
                b = max(b, __shfl_down_sync(0xffffffffu, b, off));
            }
            if (lane == 0) { sl[c][warp] = a; sh[c][warp] = b; }
        }
        __syncthreads();
        if (warp == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                unsigned a = (lane < RB / 32) ? sl[c][lane] : 0xffffffffu;
                unsigned b = (lane < RB / 32) ? sh[c][lane] : 0u;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    a = min(a, __shfl_down_sync(0xffffffffu, a, off));
                    b = max(b, __shfl_down_sync(0xffffffffu, b, off));
                }
                if (lane == 0) { atomicMin(&bb[c], a); atomicMax(&bb[3 + c], b); }
            }
        }
    }

    __device__ __forceinline__ int cell_of(const float4 p, const Grid &g, int ijk[3])
    {
        ijk[0] = min(max((int)((p.x - g.lo[0]) * g.inv), 0), g.dim[0] - 1);
        ijk[1] = min(max((int)((p.y - g.lo[1]) * g.inv), 0), g.dim[1] - 1);
        ijk[2] = min(max((int)((p.z - g.lo[2]) * g.inv), 0), g.dim[2] - 1);
        return (ijk[2] * g.dim[1] + ijk[1]) * g.dim[0] + ijk[0];
    }

    __global__ void k_cellcount(const float *__restrict__ px, int n, Grid g,
                                int *cellOf, int *cellCount)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int ijk[3];
        int q = cell_of(make_float4(px[i], px[n + i], px[2 * n + i], 0.f), g, ijk);
        cellOf[i] = q;
        atomicAdd(&cellCount[q], 1);
    }

    __global__ void k_cellscatter(int n,
                                  const int *__restrict__ cellOf,
                                  const int *__restrict__ cellStart, int *fill,
                                  int *perm, int *inv)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int q = cellOf[i];
        int at = cellStart[q] + atomicAdd(&fill[q], 1);
        perm[at] = i;
        inv[i] = at;
    }

    // x and y = x + dt v, in sorted order
    __global__ void k_gather2(const float *__restrict__ px, const float *__restrict__ pv,
                              const int *__restrict__ perm, int n, float dt,
                              float4 *__restrict__ X0s, float4 *__restrict__ Xs)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int j = perm[i];
        float ax = px[j], ay = px[n + j], az = px[2 * n + j];
        X0s[i] = make_float4(ax, ay, az, 0.f);
        Xs[i] = make_float4(ax + dt * pv[j], ay + dt * pv[n + j], az + dt * pv[2 * n + j], 0.f);
    }

    // Calls f(j) for every particle j != i (sorted order) with |x_i - x_j| < thick.
    template <typename F>
    __device__ __forceinline__ void for_each_contact(const float4 *__restrict__ X, int i,
                                                     const Grid &g,
                                                     const int *__restrict__ cellStart,
                                                     float thick, F f)
    {
        float4 pi = X[i];
        int ijk[3];
        cell_of(pi, g, ijk);
        float t2 = thick * thick;
        int x0 = max(ijk[0] - 1, 0), x1 = min(ijk[0] + 1, g.dim[0] - 1);
        int y0 = max(ijk[1] - 1, 0), y1 = min(ijk[1] + 1, g.dim[1] - 1);
        int z0 = max(ijk[2] - 1, 0), z1 = min(ijk[2] + 1, g.dim[2] - 1);
        for (int z = z0; z <= z1; ++z)
            for (int y = y0; y <= y1; ++y)
            {
                int row = (z * g.dim[1] + y) * g.dim[0];
                int j0 = cellStart[row + x0], j1 = cellStart[row + x1 + 1];
                for (int j = j0; j < j1; ++j)
                {
                    if (j == i) continue;
                    float4 pj = X[j];
                    float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                    if (dx * dx + dy * dy + dz * dz >= t2) continue;
                    f(j);
                }
            }
    }

    // Fast contact pass: up to PAIRCAP partners per particle, staged in shared
    // memory and compacted per block. Flags *over when a particle has more.
    __global__ __launch_bounds__(IB)
    void k_csr(const float4 *__restrict__ X, int n, Grid g,
               const int *__restrict__ cellStart, float thick,
               int *ctr, int *coff, int *ent, int *over)
    {
        __shared__ int sh_stage[IB * PAIRCAP];
        __shared__ int sh_off[IB + 1], sh_wsum[IB / 32], sh_base;
        const int t = threadIdx.x;
        const int i = blockIdx.x * IB + t;
        int m = 0;
        if (i < n)
        {
            for_each_contact(X, i, g, cellStart, thick, [&](int j) {
                if (m < PAIRCAP) sh_stage[t * PAIRCAP + m] = j;
                ++m;
            });
            if (m > PAIRCAP) { *over = 1; m = PAIRCAP; }
        }
        int x = m, lane = t & 31, warp = t >> 5;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            int y = __shfl_up_sync(0xffffffffu, x, off);
            if (lane >= off) x += y;
        }
        if (lane == 31) sh_wsum[warp] = x;
        __syncthreads();
        if (t == 0)
        {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < IB / 32; ++w) { int v = sh_wsum[w]; sh_wsum[w] = acc; acc += v; }
            sh_base = atomicAdd(ctr, acc);
            sh_off[IB] = acc;
        }
        __syncthreads();
        int incl = x + sh_wsum[warp];
        const int base = sh_base, tot = sh_off[IB];
        sh_off[t] = incl - m;
        __syncthreads();
        coff[blockIdx.x * (IB + 1) + t] = base + sh_off[t];
        if (t == 0) coff[blockIdx.x * (IB + 1) + IB] = base + tot;
        for (int k = t; k < tot; k += IB)
        {
            int lo = 0, hi = IB;
#pragma unroll
            for (int b = IB; b > 1; b >>= 1)
            {
                int mid = (lo + hi) >> 1;
                if (sh_off[mid] <= k) lo = mid; else hi = mid;
            }
            ent[base + k] = sh_stage[lo * PAIRCAP + (k - sh_off[lo])];
        }
    }

    // Exact contact pass, used only when the fast pass overflowed: count ...
    __global__ void k_ccount(const float4 *__restrict__ X, int n, Grid g,
                             const int *__restrict__ cellStart, float thick,
                             int *cnt, unsigned long long *total)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i > n) return;
        int m = 0;
        if (i < n)
            for_each_contact(X, i, g, cellStart, thick, [&](int) { ++m; });
        cnt[i] = m;
        if (m) atomicAdd(total, (unsigned long long)m);
    }

    // ... then fill the per-block offsets and the entries from the scanned counts.
    __global__ __launch_bounds__(IB)
    void k_cfill(const float4 *__restrict__ X, int n, Grid g,
                 const int *__restrict__ cellStart, float thick,
                 const int *__restrict__ start, int *coff, int *ent)
    {
        const int t = threadIdx.x;
        const int i = blockIdx.x * IB + t;
        coff[blockIdx.x * (IB + 1) + t] = start[min(i, n)];
        if (t == 0) coff[blockIdx.x * (IB + 1) + IB] = start[min(i + IB, n)];
        if (i >= n) return;
        int at = start[i];
        for_each_contact(X, i, g, cellStart, thick, [&](int j) { ent[at++] = j; });
    }

    __device__ __forceinline__ int dict_slot(unsigned k)
    {
        return (int)((k * 2654435761u) >> (32 - DBITS));
    }

    // Table of the distinct rest lengths (at most DCAP); *over when they do
    // not fit.
    __global__ void k_restdict(const float *__restrict__ rest, int ns,
                               unsigned *tbl, int *over)
    {
        __shared__ unsigned sh[DCAP];
        __shared__ int sh_over;
        if (threadIdx.x < DCAP) sh[threadIdx.x] = DEMPTY;
        if (threadIdx.x == 0) sh_over = 0;
        __syncthreads();
        for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < ns;
             s += gridDim.x * blockDim.x)
        {
            unsigned k = __float_as_uint(rest[s]);
            if (k == DEMPTY) { sh_over = 1; continue; }
            int h = dict_slot(k);
            for (int probe = 0;; ++probe)
            {
                if (probe == DCAP) { sh_over = 1; break; }
                int slot = (h + probe) & (DCAP - 1);
                unsigned cur = sh[slot];
                if (cur == k) break;
                if (cur == DEMPTY)
                {
                    unsigned old = atomicCAS(&sh[slot], DEMPTY, k);
                    if (old == DEMPTY || old == k) break;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < DCAP && sh[threadIdx.x] != DEMPTY)
        {
            unsigned k = sh[threadIdx.x];
            int h = dict_slot(k);
            for (int probe = 0;; ++probe)
            {
                if (probe == DCAP) { sh_over = 1; break; }
                int slot = (h + probe) & (DCAP - 1);
                unsigned cur = *(volatile unsigned *)&tbl[slot];
                if (cur == k) break;
                if (cur == DEMPTY)
                {
                    unsigned old = atomicCAS(&tbl[slot], DEMPTY, k);
                    if (old == DEMPTY || old == k) break;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0 && sh_over) *over = 1;
    }

    __device__ __forceinline__ unsigned dict_code(unsigned k, const unsigned *__restrict__ tbl)
    {
        int h = dict_slot(k);
#pragma unroll 1
        for (int probe = 0; probe < DCAP; ++probe)
        {
            int slot = (h + probe) & (DCAP - 1);
            if (tbl[slot] == k) return (unsigned)slot;
        }
        return 0u;
    }

    template <typename V>
    __global__ void k_springemit(const int *__restrict__ sa, const int *__restrict__ sb,
                                 const float *__restrict__ rest, const int *__restrict__ inv,
                                 int ns, const unsigned *__restrict__ tbl, int *ctr,
                                 unsigned *key, V *val)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        bool live = s < ns;
        int i = 0, j = 0, two = 0, nout = 0;
        unsigned long long R = 0;
        if (live)
        {
            i = inv[sa[s]]; j = inv[sb[s]];
            unsigned L = __float_as_uint(rest[s]);
            if (sizeof(V) == 4) R = (unsigned long long)dict_code(L, tbl) << (GB + PBITS);
            else                R = (unsigned long long)L << 32;
            two = ((i / IB) == (j / IB));
            nout = two ? 1 : 2;
        }
        const int lane = threadIdx.x & 31;
        int pre = nout;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            int v = __shfl_up_sync(0xffffffffu, pre, off);
            if (lane >= off) pre += v;
        }
        __shared__ int sh_w[VB / 32], sh_base;
        const int warp = threadIdx.x >> 5;
        if (lane == 31) sh_w[warp] = pre;
        __syncthreads();
        if (threadIdx.x == 0)
        {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < VB / 32; ++w) { int v = sh_w[w]; sh_w[w] = acc; acc += v; }
            sh_base = atomicAdd(ctr, acc);
        }
        __syncthreads();
        int at = sh_base + sh_w[warp] + pre - nout;
        if (!live) return;
        if (two)
        {
            key[at] = (unsigned)i >> GB;
            val[at] = (V)(R | SFLAG | ((unsigned long long)(j & (IB - 1)) << GB) |
                          ((unsigned)i & (GSZ - 1)));
        }
        else
        {
            key[at]     = (unsigned)i >> GB;
            val[at]     = (V)(R | ((unsigned long long)(unsigned)j << GB) |
                              ((unsigned)i & (GSZ - 1)));
            key[at + 1] = (unsigned)j >> GB;
            val[at + 1] = (V)(R | ((unsigned long long)(unsigned)i << GB) |
                              ((unsigned)j & (GSZ - 1)));
        }
    }

    __global__ void k_gboff(const unsigned *__restrict__ key, int m, int nb, int *off)
    {
        int g = blockIdx.x * blockDim.x + threadIdx.x;
        if (g > nb) return;
        int lo = 0, hi = m;
        while (lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if (key[mid] < (unsigned)g) lo = mid + 1; else hi = mid;
        }
        off[g] = lo;
    }

    __device__ __forceinline__ float4 spring_step(float px, float py, float pz,
                                                  float4 pj, float rest, float l,
                                                  float at, float iden)
    {
        float dx = px - pj.x, dy = py - pj.y, dz = pz - pj.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 <= 0.f) return make_float4(0.f, 0.f, 0.f, l);
        float r = sqrtf(d2);
        float dl = (-(r - rest) - at * l) * iden;
        float f = dl / r;
        return make_float4(dx * f, dy * f, dz * f, l + dl);
    }

    __device__ __forceinline__ float4 contact_step(float px, float py, float pz,
                                                   float4 pj, float thick, float l,
                                                   float at, float iden)
    {
        float dx = px - pj.x, dy = py - pj.y, dz = pz - pj.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float r = sqrtf(d2);
        float C = r - thick;
        if (C >= 0.f || d2 <= 0.f) return make_float4(0.f, 0.f, 0.f, l);
        float dl = (-C - at * l) * iden;
        if (l + dl < 0.f) dl = -l;
        float f = dl / r;
        return make_float4(dx * f, dy * f, dz * f, l + dl);
    }

    template <typename V, bool FIRST>
    __launch_bounds__(IB, 4)
    __global__ void k_iter(const float4 *__restrict__ Xin, float4 *__restrict__ Xout,
                           const V *__restrict__ sent,
                           const int *__restrict__ boff, float *__restrict__ slam,
                           const int *__restrict__ cent, const int *__restrict__ coff,
                           float *__restrict__ clam, const unsigned *__restrict__ tbl,
                           float *__restrict__ wgt, int n, int nb, float relax,
                           float thick, float at, float iden)
    {
        __shared__ int sh_boff[NBK + 1], sh_coff[IB + 1];
        __shared__ unsigned sh_tbl[sizeof(V) == 4 ? DCAP : 1];
        __shared__ float sh_px[IB], sh_py[IB], sh_pz[IB];
        __shared__ float sh_ax[IB], sh_ay[IB], sh_az[IB];
        __shared__ int sh_cnt[IB];
        const int t = threadIdx.x;
        const int i0 = blockIdx.x * IB;
        const int i = i0 + t;
        {
            float4 p = (i < n) ? Xin[i] : make_float4(0.f, 0.f, 0.f, 0.f);
            sh_px[t] = p.x; sh_py[t] = p.y; sh_pz[t] = p.z;
            sh_coff[t] = coff[blockIdx.x * (IB + 1) + t];
        }
        sh_ax[t] = 0.f; sh_ay[t] = 0.f; sh_az[t] = 0.f; sh_cnt[t] = 0;
        if (sizeof(V) == 4 && t < DCAP) sh_tbl[t] = tbl[t];
        if (t < NBK) sh_boff[t] = boff[min((i0 >> GB) + t, nb)];
        if (t == 0)
        {
            sh_boff[NBK] = boff[min((i0 >> GB) + NBK, nb)];
            sh_coff[IB] = coff[blockIdx.x * (IB + 1) + IB];
        }
        __syncthreads();

        {
            const int s1 = sh_boff[NBK];
            for (int p = sh_boff[0] + t; p < s1; p += U * IB)
            {
                int pp[U], ow[U], pt[U];
                unsigned rs[U];
                bool ok[U];
                float4 qq[U];
                float ll[U];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    ok[u] = (p + u * IB) < s1;
                    pp[u] = ok[u] ? p + u * IB : p;
                }
                unsigned long long ee[U];
#pragma unroll
                for (int u = 0; u < U; ++u) ee[u] = (unsigned long long)sent[pp[u]];
                bool tw[U];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    int lo = 0, hi = NBK;
#pragma unroll
                    for (int b = NBK; b > 1; b >>= 1)
                    {
                        int m = (lo + hi) >> 1;
                        if (sh_boff[m] <= pp[u]) lo = m; else hi = m;
                    }
                    ow[u] = (lo << GB) | (int)((unsigned)ee[u] & (GSZ - 1));
                    tw[u] = ((unsigned)ee[u] & SFLAG) != 0u;
                    if (sizeof(V) == 4)
                    {
                        rs[u] = sh_tbl[((unsigned)ee[u] >> (GB + PBITS)) & (DCAP - 1)];
                        pt[u] = (int)(((unsigned)ee[u] >> GB) & ((1u << PBITS) - 1));
                    }
                    else
                    {
                        rs[u] = (unsigned)(ee[u] >> 32);
                        pt[u] = (int)(((unsigned)ee[u] & ~SFLAG) >> GB);
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u)
                    qq[u] = tw[u] ? make_float4(0.f, 0.f, 0.f, 0.f) : Xin[pt[u]];
#pragma unroll
                for (int u = 0; u < U; ++u) ll[u] = FIRST ? 0.f : slam[pp[u]];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    if (!ok[u]) continue;
                    int o2 = pt[u] & (IB - 1);
                    float4 pj = tw[u] ? make_float4(sh_px[o2], sh_py[o2], sh_pz[o2], 0.f)
                                      : qq[u];
                    float4 a = spring_step(sh_px[ow[u]], sh_py[ow[u]], sh_pz[ow[u]], pj,
                                           __uint_as_float(rs[u]), ll[u], at, iden);
                    slam[pp[u]] = a.w;
                    if (FIRST) atomicAdd(&sh_cnt[ow[u]], 1);
                    atomicAdd(&sh_ax[ow[u]], a.x);
                    atomicAdd(&sh_ay[ow[u]], a.y);
                    atomicAdd(&sh_az[ow[u]], a.z);
                    if (tw[u])
                    {
                        if (FIRST) atomicAdd(&sh_cnt[o2], 1);
                        atomicAdd(&sh_ax[o2], -a.x);
                        atomicAdd(&sh_ay[o2], -a.y);
                        atomicAdd(&sh_az[o2], -a.z);
                    }
                }
            }
        }
        {
            const int s1 = sh_coff[IB];
            for (int p = sh_coff[0] + t; p < s1; p += U * IB)
            {
                int pp[U], ow[U], pt[U];
                bool ok[U];
                float4 qq[U];
                float ll[U];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    ok[u] = (p + u * IB) < s1;
                    pp[u] = ok[u] ? p + u * IB : p;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) pt[u] = cent[pp[u]];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    int lo = 0, hi = IB;
#pragma unroll
                    for (int b = IB; b > 1; b >>= 1)
                    {
                        int m = (lo + hi) >> 1;
                        if (sh_coff[m] <= pp[u]) lo = m; else hi = m;
                    }
                    ow[u] = lo;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) qq[u] = Xin[pt[u]];
#pragma unroll
                for (int u = 0; u < U; ++u) ll[u] = FIRST ? 0.f : clam[pp[u]];
#pragma unroll
                for (int u = 0; u < U; ++u)
                {
                    if (!ok[u]) continue;
                    float4 a = contact_step(sh_px[ow[u]], sh_py[ow[u]], sh_pz[ow[u]], qq[u],
                                            thick, ll[u], at, iden);
                    clam[pp[u]] = a.w;
                    atomicAdd(&sh_ax[ow[u]], a.x);
                    atomicAdd(&sh_ay[ow[u]], a.y);
                    atomicAdd(&sh_az[ow[u]], a.z);
                }
            }
        }
        __syncthreads();
        if (i >= n) return;
        // relax / count[i], fixed for the step: formed on the first iteration
        float w;
        if (FIRST)
        {
            int c = sh_cnt[t] + (sh_coff[t + 1] - sh_coff[t]);
            w = (c > 0) ? (relax / (float)c) : 0.f;
            wgt[i] = w;
        }
        else
            w = wgt[i];
        Xout[i] = make_float4(fmaf(w, sh_ax[t], sh_px[t]),
                              fmaf(w, sh_ay[t], sh_py[t]),
                              fmaf(w, sh_az[t], sh_pz[t]), 0.f);
    }

    __global__ void k_out_gather(const float4 *__restrict__ X, const int *__restrict__ inv,
                                 const float *__restrict__ px, int n, float idt,
                                 float *__restrict__ ox, float *__restrict__ ov)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 a = X[inv[i]];
        ox[i] = a.x; ox[n + i] = a.y; ox[2 * n + i] = a.z;
        ov[i] = (a.x - px[i]) * idt;
        ov[n + i] = (a.y - px[n + i]) * idt;
        ov[2 * n + i] = (a.z - px[2 * n + i]) * idt;
    }


    class Xpbd
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<int, py::array::c_style> spring,
                   py::array_t<float, py::array::c_style> rest_len,
                   float stiff,
                   float thickness,
                   float dt,
                   int num_iters,
                   float relax)
        {
            auto bx = par_x.request(), bv = par_v.request();
            auto bs = spring.request(), br = rest_len.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bx.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            if (bs.ndim != 2 || bs.shape[0] != 2)
                throw std::runtime_error("spring must have shape (2, num_springs)");
            if (br.ndim != 1 || br.shape[0] != bs.shape[1])
                throw std::runtime_error("rest_len must have shape (num_springs,)");
            num_particles_ = static_cast<int>(bx.shape[1]);
            num_springs_ = static_cast<int>(bs.shape[1]);
            stiff_ = stiff;
            thickness_ = thickness;
            dt_ = dt;
            num_iters_ = num_iters;
            relax_ = relax;

            const size_t vbytes = sizeof(float) * 3 * num_particles_;
            const size_t sbytes = sizeof(int) * 2 * num_springs_;
            const size_t rbytes = sizeof(float) * num_springs_;
            ck(cudaMalloc(&d_par_x_, vbytes), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_v_, vbytes), "cudaMalloc par_v");
            ck(cudaMalloc(&d_spring_, sbytes), "cudaMalloc spring");
            ck(cudaMalloc(&d_rest_len_, rbytes), "cudaMalloc rest_len");
            ck(cudaMalloc(&d_o_x_, vbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_v_, vbytes), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_x_, bx.ptr, vbytes, cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_v_, bv.ptr, vbytes, cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_spring_, bs.ptr, sbytes, cudaMemcpyHostToDevice), "H2D spring");
            ck(cudaMemcpy(d_rest_len_, br.ptr, rbytes, cudaMemcpyHostToDevice), "H2D rest_len");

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

        // (3) output: copy the output device buffers into the provided numpy
        // arrays, each of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_v)
        {
            auto bx = o_x.request(), bv = o_v.request();
            if (bx.ndim != 2 || bx.shape[0] != 3 || bx.shape[1] != num_particles_)
                throw std::runtime_error("o_x must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            const size_t vbytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bx.ptr, d_o_x_, vbytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(bv.ptr, d_o_v_, vbytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~Xpbd()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_v_);
            cudaFree(d_spring_);
            cudaFree(d_rest_len_);
            cudaFree(d_o_x_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0, num_springs_ = 0;
        float stiff_ = 0.0f, thickness_ = 0.0f, dt_ = 0.0f;
        int num_iters_ = 0;
        float relax_ = 0.0f;

        // Input device buffers, laid out exactly as par_x and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_v_ = nullptr;

        // Input device buffer, laid out exactly as spring: int32,
        // (2, num_springs), row-major (row 0 = a_s, row 1 = b_s). compute()
        // may overwrite it.
        int *d_spring_ = nullptr;

        // Input device buffer, laid out exactly as rest_len: float32,
        // (num_springs,). compute() may overwrite it.
        float *d_rest_len_ = nullptr;

        // Output device buffers, laid out exactly as o_x and o_v: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;
            s_ = num_springs_;
            if ((long long)n_ > (1LL << (31 - GB)))
                throw std::runtime_error("num_particles above the spring record's "
                                         "range (2^26)");

            const size_t np = (size_t)n_, ns = (size_t)s_;
            const size_t v4 = np * sizeof(float4);
            ccap_ = np * PAIRCAP;
            scap_ = 2 * ns;
            ck(cudaMalloc(&d_slam_, scap_ * sizeof(float)), "malloc spring lambda");
            ck(cudaMalloc(&d_Xs_, v4), "malloc Xs");
            ck(cudaMalloc(&d_Xs2_, v4), "malloc Xs2");
            ck(cudaMalloc(&d_X0s_, v4), "malloc X0s");
            ck(cudaMalloc(&d_perm_, np * sizeof(int)), "malloc perm");
            ck(cudaMalloc(&d_wgt_, np * sizeof(float)), "malloc weights");
            ck(cudaMalloc(&d_inv_, np * sizeof(int)), "malloc inv");
            ck(cudaMalloc(&d_cellOf_, (np + 1) * sizeof(int)), "malloc cell of");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(unsigned)), "malloc bb");
            ck(cudaMalloc(&d_cellCnt_, ((size_t)NCELL_MAX + 1) * sizeof(int)), "malloc cell cnt");
            ck(cudaMalloc(&d_cellStart_, ((size_t)NCELL_MAX + 1) * sizeof(int)), "malloc cell start");
            ck(cudaMalloc(&d_cellFill_, ((size_t)NCELL_MAX > np + 1 ? (size_t)NCELL_MAX : np + 1) * sizeof(int)),
               "malloc cell fill");
            ck(cudaMalloc(&d_coff_, ((np + IB - 1) / IB) * (IB + 1) * sizeof(int)),
               "malloc contact off");
            ck(cudaMalloc(&d_soff_, (np + 1) * sizeof(int)), "malloc spring off");
            ck(cudaMalloc(&d_stat_, ST_N * sizeof(int) + sizeof(unsigned long long)),
               "malloc status");
            ck(cudaMalloc(&d_cent_, ccap_ * sizeof(int)), "malloc contact ent");
            ck(cudaMalloc(&d_clam_, ccap_ * sizeof(float)), "malloc contact lambda");
            ck(cudaMalloc(&d_sent_, scap_ * sizeof(unsigned long long)), "malloc spring ent");
            ck(cudaMalloc(&d_sval_, scap_ * sizeof(unsigned long long)), "malloc spring val");
            ck(cudaMalloc(&d_skey_, scap_ * sizeof(unsigned)), "malloc spring key");
            ck(cudaMalloc(&d_skey2_, scap_ * sizeof(unsigned)), "malloc spring key2");
            ck(cudaMalloc(&d_dict_, DCAP * sizeof(unsigned)), "malloc rest table");
            ck(cudaMallocHost(&h_stat_, ST_N * sizeof(int) + sizeof(unsigned long long)),
               "malloc host status");
            ck(cudaMallocHost(&h_bb_, 6 * sizeof(unsigned)), "malloc host bbox");
            // size queries only: with a null buffer cub launches nothing
            size_t b = 0, b2 = 0;
            const size_t nscan = (size_t)NCELL_MAX > np ? (size_t)NCELL_MAX : np;
            cub::DeviceScan::ExclusiveSum(nullptr, b, (const int *)nullptr,
                                          (int *)nullptr, (int)nscan + 1);
            cub::DeviceRadixSort::SortPairs(nullptr, b2, (const unsigned *)nullptr,
                                            (unsigned *)nullptr,
                                            (const unsigned long long *)nullptr,
                                            (unsigned long long *)nullptr, (int)scap_);
            cub_bytes_ = b > b2 ? b : b2;
            ck(cudaMalloc(&d_cub_, cub_bytes_), "malloc cub temp");
        }

        // Uniform grid over the bounding box of x, cells at least `thickness`
        // wide so a 3x3x3 neighbourhood holds every contact partner. The cell
        // is widened by the float rounding the cell index can carry, so two
        // particles closer than the thickness never land two cells apart.
        Grid make_grid() const
        {
            float lo[3], hi[3];
            for (int c = 0; c < 3; ++c) { lo[c] = host_unord(h_bb_[c]); hi[c] = host_unord(h_bb_[3 + c]); }
            Grid G;
            float cell = thickness_;
            long long tot;
            for (;;)
            {
                tot = 1;
                int dmax = 1;
                for (int c = 0; c < 3; ++c)
                {
                    G.dim[c] = (int)std::floor((hi[c] - lo[c]) / cell) + 1;
                    if (G.dim[c] < 1) G.dim[c] = 1;
                    tot *= G.dim[c];
                    dmax = G.dim[c] > dmax ? G.dim[c] : dmax;
                }
                if (tot > (long long)NCELL_MAX) { cell *= 1.26f; continue; }
                const float need = thickness_ * (1.f + (8.f * (float)dmax + 16.f) * 5.96e-8f);
                if (cell >= need) break;
                cell = need;
            }
            for (int c = 0; c < 3; ++c) G.lo[c] = lo[c] - 1e-4f * cell;
            G.inv = 1.f / cell;
            G.ncell = (int)tot;
            return G;
        }

        void compute()
        {
            const int *d_sa_ = d_spring_;
            const int *d_sb_ = d_spring_ + s_;
            const float *d_rest_ = d_rest_len_;

            const int nv = n_, ns = s_;
            const int gv = (nv + VB - 1) / VB, gs = (ns + VB - 1) / VB;
            const int gi = (nv + IB - 1) / IB;
            const float at = 1.f / (stiff_ * dt_ * dt_);
            const float iden = 1.f / (2.f + at);
            if (nv == 0) return;
            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned)), "bb lo");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 3 * sizeof(unsigned)), "bb hi");
            ck(cudaMemsetAsync(d_dict_, 0xff, DCAP * sizeof(unsigned)), "clear rest table");
            ck(cudaMemsetAsync(d_stat_, 0, ST_N * sizeof(int) + sizeof(unsigned long long)),
               "clear status");
            k_bbox<<<RG, RB>>>(d_par_x_, nv, d_bb_);
            k_restdict<<<RG, RB>>>(d_rest_, ns, d_dict_, d_stat_ + ST_ROVER);
            ck(cudaMemcpy(h_bb_, d_bb_, 6 * sizeof(unsigned), cudaMemcpyDeviceToHost), "D2H bbox");
            ck(cudaMemcpy(h_stat_, d_stat_, ST_N * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H rest table verdict");
            const bool pack = (h_stat_[ST_ROVER] == 0) && (nv <= (1 << PBITS));
            const Grid G = make_grid();

            ck(cudaMemsetAsync(d_cellCnt_, 0, ((size_t)G.ncell + 1) * sizeof(int)), "clear cell cnt");
            ck(cudaMemsetAsync(d_cellFill_, 0, (size_t)G.ncell * sizeof(int)), "clear cell fill");
            k_cellcount<<<gv, VB>>>(d_par_x_, nv, G, d_cellOf_, d_cellCnt_);
            {
                size_t bytes = cub_bytes_;
                cub::DeviceScan::ExclusiveSum(d_cub_, bytes, d_cellCnt_, d_cellStart_, G.ncell + 1);
            }
            k_cellscatter<<<gv, VB>>>(nv, d_cellOf_, d_cellStart_,
                                      d_cellFill_, d_perm_, d_inv_);
            k_gather2<<<gv, VB>>>(d_par_x_, d_par_v_, d_perm_, nv, dt_, d_X0s_, d_Xs_);

            k_csr<<<gi, IB>>>(d_X0s_, nv, G, d_cellStart_, thickness_, d_stat_ + ST_CONTACTS,
                              d_coff_, d_cent_, d_stat_ + ST_COVER);

            const int nbk = (nv + GSZ - 1) >> GB;
            int kb = 1; while ((1u << kb) <= (unsigned)nbk) ++kb;
            unsigned *vin = (unsigned *)d_sval_, *vout = (unsigned *)d_sent_;
            if (ns == 0)
                ; // no spring records
            else if (pack)
                k_springemit<unsigned><<<gs, VB>>>(d_sa_, d_sb_, d_rest_, d_inv_, ns,
                                                   d_dict_, d_stat_ + ST_SPRINGS, d_skey_, vin);
            else
                k_springemit<unsigned long long><<<gs, VB>>>(d_sa_, d_sb_, d_rest_, d_inv_,
                                                             ns, d_dict_, d_stat_ + ST_SPRINGS,
                                                             d_skey_, d_sval_);
            ck(cudaMemcpy(h_stat_, d_stat_, ST_N * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H spring records");
            const int ne = h_stat_[ST_SPRINGS];
            if (h_stat_[ST_COVER])
                exact_contacts(G);
            {
                size_t bytes = cub_bytes_;
                if (pack)
                    cub::DeviceRadixSort::SortPairs(d_cub_, bytes, d_skey_, d_skey2_,
                                                    vin, vout, ne, 0, kb);
                else
                    cub::DeviceRadixSort::SortPairs(d_cub_, bytes, d_skey_, d_skey2_,
                                                    d_sval_, d_sent_, ne, 0, kb);
            }
            k_gboff<<<(nbk + VB) / VB, VB>>>(d_skey2_, ne, nbk, d_soff_);
            float4 *A = d_Xs_, *B = d_Xs2_;
            const float idt = 1.f / dt_;
            // keep the spring multipliers resident in L2 across the iterations
            {
                int dev = 0, cap = 0;
                l2set_ = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&cap, cudaDevAttrMaxPersistingL2CacheSize,
                                           dev) == cudaSuccess && cap > 0)
                {
                    size_t want = scap_ * sizeof(float);
                    if (want > L2MAX) want = L2MAX;
                    l2set_ = want < (size_t)cap ? want : (size_t)cap;
                    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2set_) != cudaSuccess)
                    {
                        l2set_ = 0;
                        cudaGetLastError(); // an optimization declined, not a failure
                    }
                }
            }
            if (l2set_)
            {
                cudaStreamAttrValue av = {};
                av.accessPolicyWindow.base_ptr = d_slam_;
                size_t want = (size_t)ne * sizeof(float);
                av.accessPolicyWindow.num_bytes = want < l2set_ ? want : l2set_;
                av.accessPolicyWindow.hitRatio = 1.f;
                av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                if (cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &av)
                    != cudaSuccess)
                    l2set_ = 0;
            }
            for (int it = 0; it < num_iters_; ++it)
            {
                if (pack && it == 0)
                    k_iter<unsigned, true><<<gi, IB>>>(A, B, (const unsigned *)d_sent_, d_soff_,
                                                 d_slam_, d_cent_, d_coff_, d_clam_,
                                                 d_dict_, d_wgt_, nv, nbk, relax_, thickness_, at, iden);
                else if (pack)
                    k_iter<unsigned, false><<<gi, IB>>>(A, B, (const unsigned *)d_sent_, d_soff_,
                                                 d_slam_, d_cent_, d_coff_, d_clam_,
                                                 d_dict_, d_wgt_, nv, nbk, relax_, thickness_, at, iden);
                else if (it == 0)
                    k_iter<unsigned long long, true><<<gi, IB>>>(A, B, d_sent_, d_soff_,
                                                 d_slam_, d_cent_, d_coff_, d_clam_,
                                                 d_dict_, d_wgt_, nv, nbk, relax_, thickness_, at, iden);
                else
                    k_iter<unsigned long long, false><<<gi, IB>>>(A, B, d_sent_, d_soff_,
                                                 d_slam_, d_cent_, d_coff_, d_clam_,
                                                 d_dict_, d_wgt_, nv, nbk, relax_, thickness_, at, iden);
                float4 *t = A; A = B; B = t;
            }
            if (l2set_)
            {
                cudaStreamAttrValue av = {};
                cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &av);
            }
            k_out_gather<<<gv, VB>>>(A, d_inv_, d_par_x_, nv, idt, d_o_x_, d_o_v_);
            ck(cudaGetLastError(), "compute");
        }

        // Rebuild the contact lists exactly (a particle had more than PAIRCAP
        // partners): count, scan, grow the storage if needed, fill.
        void exact_contacts(const Grid &G)
        {
            const int nv = n_;
            unsigned long long *d_ctot = (unsigned long long *)(d_stat_ + ST_N);
            k_ccount<<<(nv + 1 + VB - 1) / VB, VB>>>(d_X0s_, nv, G, d_cellStart_, thickness_,
                                                   d_cellOf_, d_ctot);
            ck(cudaMemcpy(h_stat_ + ST_N, d_ctot, sizeof(unsigned long long),
                          cudaMemcpyDeviceToHost), "D2H contact total");
            const unsigned long long tot = *(unsigned long long *)(h_stat_ + ST_N);
            if (tot > (unsigned long long)INT_MAX)
                throw std::runtime_error("more contact entries than a 32-bit index can hold");
            if (tot > ccap_)
            {
                cudaFree(d_cent_); d_cent_ = nullptr;
                cudaFree(d_clam_); d_clam_ = nullptr;
                ccap_ = (size_t)tot;
                ck(cudaMalloc(&d_cent_, ccap_ * sizeof(int)), "malloc contact ent");
                ck(cudaMalloc(&d_clam_, ccap_ * sizeof(float)), "malloc contact lambda");
            }
            {
                size_t bytes = cub_bytes_;
                cub::DeviceScan::ExclusiveSum(d_cub_, bytes, d_cellOf_, d_cellFill_, nv + 1);
            }
            k_cfill<<<(nv + IB - 1) / IB, IB>>>(d_X0s_, nv, G, d_cellStart_, thickness_,
                                                d_cellFill_, d_coff_, d_cent_);
        }

        void release()
        {
            for (void **p : {(void **)&d_Xs_, (void **)&d_Xs2_,
                             (void **)&d_X0s_, (void **)&d_perm_, (void **)&d_wgt_,
                             (void **)&d_inv_, (void **)&d_cellOf_, (void **)&d_bb_,
                             (void **)&d_cellCnt_, (void **)&d_cellStart_, (void **)&d_cellFill_,
                             (void **)&d_coff_, (void **)&d_soff_,
                             (void **)&d_stat_, (void **)&d_cent_, (void **)&d_clam_,
                             (void **)&d_sent_, (void **)&d_sval_, (void **)&d_skey_,
                             (void **)&d_skey2_, (void **)&d_slam_, (void **)&d_dict_,
                             (void **)&d_cub_})
                if (*p) { cudaFree(*p); *p = nullptr; }
            if (h_stat_) { cudaFreeHost(h_stat_); h_stat_ = nullptr; }
            if (h_bb_) { cudaFreeHost(h_bb_); h_bb_ = nullptr; }
            if (l2set_) { cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0); l2set_ = 0; }
        }

        int n_ = 0, s_ = 0;
        size_t ccap_ = 0, scap_ = 0, cub_bytes_ = 0, l2set_ = 0;
        float *d_clam_ = nullptr, *d_slam_ = nullptr, *d_wgt_ = nullptr;
        float4 *d_Xs_ = nullptr, *d_Xs2_ = nullptr;
        float4 *d_X0s_ = nullptr;
        unsigned *d_bb_ = nullptr, *h_bb_ = nullptr, *d_dict_ = nullptr;
        int *d_perm_ = nullptr, *d_inv_ = nullptr, *d_cellOf_ = nullptr;
        int *d_cellCnt_ = nullptr, *d_cellStart_ = nullptr, *d_cellFill_ = nullptr;
        int *d_coff_ = nullptr, *d_soff_ = nullptr, *d_stat_ = nullptr, *h_stat_ = nullptr;
        int *d_cent_ = nullptr;
        unsigned long long *d_sent_ = nullptr, *d_sval_ = nullptr;
        unsigned *d_skey_ = nullptr, *d_skey2_ = nullptr;
        void *d_cub_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(xpbd_ref, m)
{
    m.doc() = "pybind11 + CUDA: one implicit mass-spring integration step solved "
              "by XPBD";

    py::class_<ref_impl::Xpbd>(m, "Xpbd")
        .def(py::init<>())
        .def("input", &ref_impl::Xpbd::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("spring"),
             py::arg("rest_len"), py::arg("stiff"), py::arg("thickness"),
             py::arg("dt"), py::arg("num_iters"), py::arg("relax"),
             "Input the particle positions par_x and velocities par_v, the "
             "spring endpoints spring and rest lengths rest_len, and the "
             "scalar parameters, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &ref_impl::Xpbd::exec,
             "Run one XPBD step on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::Xpbd::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
