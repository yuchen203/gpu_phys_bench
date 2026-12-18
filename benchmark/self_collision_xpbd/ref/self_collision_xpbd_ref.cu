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

    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Particles are sorted by grid cell (cells at least `thickness` wide).
    // Every particle keeps the list of its contact partners -- a pair is
    // stored once per side, and both sides evolve identical multipliers --
    // in a per-warp jagged-diagonal layout: the k-th partner of every lane
    // whose count exceeds k sits in one run, so the iteration's loads
    // coalesce. Counts are one byte on the fast path, which also caps the
    // storage at PAIRCAP entries per particle; a particle with more makes
    // compute() redo the search with int counts and exactly sized storage.
    static const int PAIRCAP = 16;
    static const int STAGE = 8;      // partners staged in shared memory per pass
    static const int TB = 256;       // contact search block
    static const int IB = 256;       // iteration block
    static const int VB = 256;
    static const int RB = 256;
    static const int RG = 512;
    static const int PUBW = 128;
    static const int NCELL_MAX = 1 << 23;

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


    __device__ __forceinline__ int jds_rank(int m, int mmax, int lane)
    {
        int rank = 0;
        unsigned lt = (1u << lane) - 1u;
        for (int d = 1; d <= mmax; ++d)
        {
            unsigned b = __ballot_sync(0xffffffffu, m == d);
            if (d > m) rank += __popc(b);
            else if (d == m) rank += __popc(b & lt);
        }
        return rank;
    }

    __device__ __forceinline__ unsigned ford(float f)
    {
        unsigned i = __float_as_uint(f);
        return (i & 0x80000000u) ? ~i : (i | 0x80000000u);
    }

    __global__ void k_bbox(const float *__restrict__ pp, int n, unsigned *part)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float q[3] = {pp[i], pp[n + i], pp[2 * n + i]};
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
                if (lane == 0) { part[blockIdx.x * 6 + c] = a; part[blockIdx.x * 6 + 3 + c] = b; }
            }
        }
    }



    __global__ void k_pub(const unsigned *__restrict__ part, int nb,
                          unsigned *__restrict__ out, int *ctr, int *pad)
    {
        __shared__ unsigned sl[3][PUBW / 32], sh[3][PUBW / 32];
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int b = t; b < nb; b += PUBW)
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = min(lo[c], part[b * 6 + c]);
                hi[c] = max(hi[c], part[b * 6 + 3 + c]);
            }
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
        if (t == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                unsigned a = sl[c][0], b = sh[c][0];
#pragma unroll
                for (int w = 1; w < PUBW / 32; ++w) { a = min(a, sl[c][w]); b = max(b, sh[c][w]); }
                out[c] = a; out[3 + c] = b;
            }
            ctr[0] = 0; ctr[1] = 0; pad[0] = 0;
            __threadfence_system();
            out[6] = 0xc0ffeeu;
        }
    }

    __device__ __forceinline__ int cell_of(const float4 p, const Grid &g, int ijk[3])
    {
        ijk[0] = min(max((int)((p.x - g.lo[0]) * g.inv), 0), g.dim[0] - 1);
        ijk[1] = min(max((int)((p.y - g.lo[1]) * g.inv), 0), g.dim[1] - 1);
        ijk[2] = min(max((int)((p.z - g.lo[2]) * g.inv), 0), g.dim[2] - 1);
        return (ijk[2] * g.dim[1] + ijk[1]) * g.dim[0] + ijk[0];
    }

    __global__ void k_cellcount(const float *__restrict__ pp, int n, Grid g,
                                int *cellCount)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int ijk[3];
        int q = cell_of(make_float4(pp[i], pp[n + i], pp[2 * n + i], 0.f), g, ijk);
        atomicAdd(&cellCount[q], 1);
    }

    __global__ void k_cellscatter(const float *__restrict__ pp, int n, Grid g,
                                  int *next, float4 *Xs, int *inv)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 p = make_float4(pp[i], pp[n + i], pp[2 * n + i], 0.f);
        int ijk[3];
        int q = cell_of(p, g, ijk);
        int at = atomicAdd(&next[q], 1);
        Xs[at] = p;
        inv[i] = at;
    }

    template <typename CT>
    __global__ __launch_bounds__(TB) void k_csr(const float4 *__restrict__ X, int n, Grid g,
                                                const int *__restrict__ cellStart,
                                                float thick, int cap, CT *cnt,
                                                int *wbase, int *ent, float *lam, int *total)
    {
        __shared__ int sh[TB * STAGE];
        __shared__ int swarp[TB / 32];
        __shared__ int sbase;
        const int tid = threadIdx.x;
        const int i = blockIdx.x * TB + tid;
        const float t2 = thick * thick;
        int m = 0;
        int x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
        float4 pi = make_float4(0.f, 0.f, 0.f, 0.f);
        if (i < n)
        {
            pi = X[i];
            int ijk[3];
            cell_of(pi, g, ijk);
            x0 = max(ijk[0] - 1, 0); x1 = min(ijk[0] + 1, g.dim[0] - 1);
            y0 = max(ijk[1] - 1, 0); y1 = min(ijk[1] + 1, g.dim[1] - 1);
            z0 = max(ijk[2] - 1, 0); z1 = min(ijk[2] + 1, g.dim[2] - 1);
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
                        if (m < STAGE) sh[m * TB + tid] = j;
                        ++m;
                    }
                }
        }

        const int lane = tid & 31, warp = tid >> 5;
        int incl = m;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            int t = __shfl_up_sync(0xffffffffu, incl, d);
            if (lane >= d) incl += t;
        }
        if (lane == 31) swarp[warp] = incl;
        __syncthreads();
        if (tid == 0)
        {
            int acc = 0;
#pragma unroll
            for (int w = 0; w < TB / 32; ++w) { int t = swarp[w]; swarp[w] = acc; acc += t; }
            sbase = atomicAdd(total, acc);
        }
        __syncthreads();
        const int base = sbase + swarp[warp] + incl - m;

        const int W0 = __shfl_sync(0xffffffffu, base, 0);
        const int mmax = (int)__reduce_max_sync(0xffffffffu, (unsigned)m);
        const int rank = jds_rank(m, mmax, lane);
        const bool ok = (i < n) && (sizeof(CT) > 1 || m <= PAIRCAP) && base + m <= cap;

        int a = W0 + rank;
        for (int lo = 0; lo < mmax; lo += STAGE)
        {
            if (lo > 0 && m > lo)
            {
                int seen = 0;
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
                            if (seen >= lo && seen < lo + STAGE)
                                sh[(seen - lo) * TB + tid] = j;
                            ++seen;
                        }
                    }
            }
            int hi = min(mmax, lo + STAGE);
            for (int k = lo; k < hi; ++k)
            {
                int A = __popc(__ballot_sync(0xffffffffu, m > k));
                if (ok && k < m)
                {
                    ent[a] = sh[(k - lo) * TB + tid];
                    lam[a] = 0.f;
                }
                a += A;
            }
        }

        if (i >= n) return;
        if (!ok) total[1] = 1;
        cnt[i] = ok ? (CT)m : (CT)0;
        if (lane == 0) wbase[i >> 5] = W0;
    }

    template <typename CT>
    __global__ __launch_bounds__(IB) void k_iter(const float4 *__restrict__ Xin, float4 *__restrict__ Xout,
                           const int *__restrict__ ent, const CT *__restrict__ cnt,
                           const int *__restrict__ wbase, float *__restrict__ lam,
                           int n, float thick, float at, float iden, float relax)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int lane = threadIdx.x & 31;
        const int m = (i < n) ? cnt[i] : 0;
        const int W0 = (i < n) ? wbase[i >> 5] : 0;
        const int mmax = (int)__reduce_max_sync(0xffffffffu, (unsigned)m);
        const int rank = jds_rank(m, mmax, lane);
        float4 pi = (i < n) ? Xin[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        float ax = 0.f, ay = 0.f, az = 0.f;
        int a = W0 + rank;
        for (int k = 0; k < mmax; ++k)
        {
            int A = __popc(__ballot_sync(0xffffffffu, m > k));
            if (k < m)
            {
                float4 pj = Xin[ent[a]];
                float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                float d2 = dx * dx + dy * dy + dz * dz;
                float r = sqrtf(d2);
                float C = r - thick;
                if (C < 0.f && d2 > 0.f)
                {
                    float l = lam[a];
                    float dl = (-C - at * l) * iden;
                    if (l + dl < 0.f) dl = -l;
                    lam[a] = l + dl;
                    float t = dl / r;
                    ax = fmaf(dx, t, ax); ay = fmaf(dy, t, ay); az = fmaf(dz, t, az);
                }
            }
            a += A;
        }
        if (i >= n) return;
        if (m)
        {
            float w = relax / (float)m;
            pi.x = fmaf(w, ax, pi.x); pi.y = fmaf(w, ay, pi.y); pi.z = fmaf(w, az, pi.z);
        }
        Xout[i] = pi;
    }

    __global__ void k_out_gather(const float4 *__restrict__ X, const int *__restrict__ inv,
                                 int n, float *op)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 a = X[inv[i]];
        op[i] = a.x; op[n + i] = a.y; op[2 * n + i] = a.z;
    }


    class SelfCollisionXpbd
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate(). There is no contact
        // list to take: the contacts are found in compute() from the
        // positions and the thickness.
        void input(py::array_t<float, py::array::c_style> par_p,
                   float thickness,
                   float stiff,
                   float dt,
                   int num_iters,
                   float relax)
        {
            auto bp = par_p.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            thickness_ = thickness;
            stiff_ = stiff;
            dt_ = dt;
            num_iters_ = num_iters;
            relax_ = relax;

            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_o_p_, bytes), "cudaMalloc o_p");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_p");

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
        // array of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p)
        {
            auto bp = o_p.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes, cudaMemcpyDeviceToHost), "D2H o_p");
        }

        ~SelfCollisionXpbd()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_o_p_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float thickness_ = 0.0f, stiff_ = 0.0f, dt_ = 0.0f;
        int num_iters_ = 0;
        float relax_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Output device buffer, laid out exactly as o_p: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;

            const size_t np = (size_t)n_;
            const size_t v4 = np * sizeof(float4);
            cap_ = (size_t)n_ * PAIRCAP;
            if (cap_ >= (size_t)0x7fffffff)
                throw std::runtime_error("PAIRCAP * num_particles must fit in an int");
            ck(cudaMalloc(&d_Xs_, v4), "malloc Xs");
            ck(cudaMalloc(&d_idx_, np * sizeof(int)), "malloc idx");
            ck(cudaMalloc(&d_bb_, (size_t)RG * 6 * sizeof(unsigned)), "malloc bb");
            ck(cudaMalloc(&d_cellCnt_, ((size_t)NCELL_MAX + 1) * sizeof(int)), "malloc cell counts");
            ck(cudaMalloc(&d_ent_, cap_ * sizeof(int)), "malloc entries");
            ck(cudaMalloc(&d_lam_, cap_ * sizeof(float)), "malloc lambda");
            ck(cudaMalloc(&d_cnt8_, np + 1), "malloc counts");
            ck(cudaMalloc(&d_cnt32_, (np + 1) * sizeof(int)), "malloc wide counts");
            ck(cudaMalloc(&d_wb_, (np / 32 + 2) * sizeof(int)), "malloc warp bases");
            ck(cudaMalloc(&d_Xs2_, v4), "malloc Xs2");
            ck(cudaMalloc(&d_cellStart_, ((size_t)NCELL_MAX + 2) * sizeof(int)), "malloc cell start");
            ck(cudaHostAlloc(&h_bb_, 8 * sizeof(unsigned), cudaHostAllocMapped),
               "malloc host bbox");
            ck(cudaHostGetDevicePointer(&d_bbdev_, h_bb_, 0), "map host bbox");
            ck(cudaMalloc(&d_ctr_, 2 * sizeof(int)), "malloc counter");
            ck(cudaMallocHost(&h_ctr_, 2 * sizeof(int)), "malloc host counter");
            // a size query only: with a null buffer cub launches nothing
            cub_bytes_ = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, cub_bytes_, (const int *)nullptr,
                                          (int *)nullptr, NCELL_MAX + 1);
            ck(cudaMalloc(&d_cub_, cub_bytes_), "malloc cub temp");
        }

        // Uniform grid over the bounding box, cells at least `thickness` wide
        // and widened by the float rounding the cell index can carry, so two
        // particles closer than the thickness never land two cells apart.
        Grid make_grid(const volatile unsigned *hb) const
        {
            float lo[3], hi[3];
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = host_unord(hb[c]);
                hi[c] = host_unord(hb[3 + c]);
            }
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
            if (n_ == 0) return;
            if (!solve<unsigned char>(d_cnt8_, (int)cap_))
            {
                // a particle had more than PAIRCAP partners: size the storage
                // exactly from the entry count the search reported and redo
                // the solve with int counts
                const long long need = (long long)(unsigned)h_ctr_[0];
                if (need > 0x7fffffffLL)
                    throw std::runtime_error("more contact entries than a 32-bit index can hold");
                if ((size_t)need > wcap_)
                {
                    if (d_went_) cudaFree(d_went_);
                    if (d_wlam_) cudaFree(d_wlam_);
                    d_went_ = nullptr; d_wlam_ = nullptr;
                    wcap_ = (size_t)need;
                    ck(cudaMalloc(&d_went_, wcap_ * sizeof(int)), "malloc entries");
                    ck(cudaMalloc(&d_wlam_, wcap_ * sizeof(float)), "malloc lambda");
                }
                if (!solve<int>(d_cnt32_, (int)wcap_))
                    throw std::runtime_error("contact storage overflowed after resizing");
            }
        }

        // One complete solve with count type CT; false if the contact storage
        // overflowed (the result is then discarded).
        template <typename CT>
        bool solve(CT *d_cnt, int cap)
        {
            const bool wide = sizeof(CT) > 1;
            int *d_ent = wide ? d_went_ : d_ent_;
            float *d_lam = wide ? d_wlam_ : d_lam_;
            const int nv = n_;
            const int gv = (nv + VB - 1) / VB;
            const float at = 1.f / (stiff_ * dt_ * dt_);
            const float iden = 1.f / (2.f + at);

            // The bounding box sizes the grid, so it is read back on the host
            // through mapped memory before the cell structure is built.
            volatile unsigned *hb = h_bb_;
            hb[6] = 0u;
            __sync_synchronize();
            k_bbox<<<RG, RB>>>(d_par_p_, nv, d_bb_);
            k_pub<<<1, PUBW>>>(d_bb_, RG, d_bbdev_, d_ctr_, d_cellStart_);
            for (unsigned long long spin = 0; hb[6] != 0xc0ffeeu; ++spin)
                if (spin == (1ull << 28))
                {
                    ck(cudaStreamSynchronize(0), "bbox publish");
                    if (hb[6] != 0xc0ffeeu)
                        throw std::runtime_error("the bounding box was never published");
                    break;
                }
            const Grid G = make_grid(hb);
            ck(cudaMemsetAsync(d_cellCnt_, 0, ((size_t)G.ncell + 1) * sizeof(int)), "clear counts");
            k_cellcount<<<gv, VB>>>(d_par_p_, nv, G, d_cellCnt_);
            {
                size_t bytes = cub_bytes_;
                cub::DeviceScan::ExclusiveSum(d_cub_, bytes, d_cellCnt_,
                                              d_cellStart_ + 1, G.ncell + 1);
            }
            k_cellscatter<<<gv, VB>>>(d_par_p_, nv, G, d_cellStart_ + 1, d_Xs_, d_idx_);
            k_csr<CT><<<(nv + TB - 1) / TB, TB>>>(d_Xs_, nv, G, d_cellStart_, thickness_,
                                                  cap, d_cnt, d_wb_, d_ent, d_lam, d_ctr_);
            float4 *A = d_Xs_, *B = d_Xs2_;
            for (int it = 0; it < num_iters_; ++it)
            {
                k_iter<CT><<<(nv + IB - 1) / IB, IB>>>(A, B, d_ent, d_cnt, d_wb_, d_lam,
                                                       nv, thickness_, at, iden, relax_);
                float4 *t = A; A = B; B = t;
            }
            k_out_gather<<<gv, VB>>>(A, d_idx_, nv, d_o_p_);
            // overflow check of the contact storage: read the entry counter back
            ck(cudaMemcpyAsync(h_ctr_, d_ctr_, 2 * sizeof(int), cudaMemcpyDeviceToHost),
               "D2H entry count");
            ck(cudaStreamSynchronize(0), "entry count");
            return h_ctr_[1] == 0;
        }

        void release()
        {
            for (void **p : {(void **)&d_Xs_,
                             (void **)&d_idx_, (void **)&d_bb_,
                             (void **)&d_cellCnt_,
                             (void **)&d_ent_, (void **)&d_lam_,
                             (void **)&d_cnt8_, (void **)&d_cnt32_, (void **)&d_wb_, (void **)&d_Xs2_,
                             (void **)&d_cellStart_,
                             (void **)&d_ctr_, (void **)&d_cub_})
            {
                if (*p) { cudaFree(*p); *p = nullptr; }
            }
            if (d_went_) { cudaFree(d_went_); d_went_ = nullptr; }
            if (d_wlam_) { cudaFree(d_wlam_); d_wlam_ = nullptr; }
            wcap_ = 0;
            if (h_ctr_) { cudaFreeHost(h_ctr_); h_ctr_ = nullptr; }
            if (h_bb_) { cudaFreeHost(h_bb_); h_bb_ = nullptr; }
        }

        int n_ = 0;
        size_t cap_ = 0, cub_bytes_ = 0, wcap_ = 0;
        int *d_went_ = nullptr;
        float *d_wlam_ = nullptr;
        float *d_lam_ = nullptr;
        float4 *d_Xs_ = nullptr, *d_Xs2_ = nullptr;
        unsigned *d_bb_ = nullptr;
        int *d_idx_ = nullptr, *d_cellCnt_ = nullptr;
        int *d_ent_ = nullptr, *d_wb_ = nullptr;
        unsigned char *d_cnt8_ = nullptr;
        int *d_cnt32_ = nullptr;
        int *d_cellStart_ = nullptr;
        unsigned *h_bb_ = nullptr, *d_bbdev_ = nullptr;
        int *d_ctr_ = nullptr, *h_ctr_ = nullptr;
        void *d_cub_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(self_collision_xpbd_ref, m)
{
    m.doc() = "pybind11 + CUDA: XPBD cloth self-collision solve";

    py::class_<ref_impl::SelfCollisionXpbd>(m, "SelfCollisionXpbd")
        .def(py::init<>())
        .def("input", &ref_impl::SelfCollisionXpbd::input,
             py::arg("par_p"), py::arg("thickness"), py::arg("stiff"),
             py::arg("dt"), py::arg("num_iters"), py::arg("relax"),
             "Input the predicted particle positions par_p and the scalar "
             "parameters, copy the array to the device, keep the scalars, and "
             "allocate.")
        .def("exec", &ref_impl::SelfCollisionXpbd::exec,
             "Run the XPBD self-collision solve on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::SelfCollisionXpbd::output,
             py::arg("o_p"),
             "Output the solved positions back into a numpy array.");
}
