#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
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

    // Particles are renumbered along a Morton curve so that springs join
    // nearby indices, and each spring is stored once, keyed by its lower
    // (renumbered) endpoint, sorted by key >> SORTLO. A block of the spring
    // kernel accumulates corrections to the WSIZE particles from its first
    // key onward in shared memory and sends the rest straight to global.
    static const int TB = 512;       // spring kernel block
    static const int SPP = 4;        // springs per thread
    static const int WBITS = 10;
    static const int WSIZE = 1 << WBITS;
    static const int SORTLO = 5;     // low key bits the spring sort ignores
    static const int DBITS = 5;      // rest-length code bits
    static const int DCAP = 1 << DBITS;
    static const unsigned DEMPTY = 0xffffffffu;
    static const int VB = 256;
    static const int RB = 256;
    static const int RG = 512;

    template <int NC>
    __device__ __forceinline__ void deposit(int v, int base, float c0, float c1, float c2,
                                            float *w, float *out, int nv)
    {
        unsigned d = (unsigned)(v - base);
        if (d < WSIZE)
        {
            atomicAdd(&w[d], c0);
            atomicAdd(&w[WSIZE + d], c1);
            atomicAdd(&w[2 * WSIZE + d], c2);
            if (NC == 4) atomicAdd(&w[3 * WSIZE + d], 1.f);
        }
        else
        {
            atomicAdd(&out[(size_t)v], c0);
            atomicAdd(&out[(size_t)nv + v], c1);
            atomicAdd(&out[(size_t)2 * nv + v], c2);
            if (NC == 4) atomicAdd(&out[(size_t)3 * nv + v], 1.f);
        }
    }

    template <int NC>
    __device__ __forceinline__ void flush(float *w, int base, float *out, int nv)
    {
        for (int i = threadIdx.x; i < WSIZE; i += blockDim.x)
        {
            int k = base + i;
            if (k >= nv) break;
            float a = w[i], b = w[WSIZE + i], c = w[2 * WSIZE + i];
            float d = (NC == 4) ? w[3 * WSIZE + i] : 0.f;
            if (a == 0.f && b == 0.f && c == 0.f && d == 0.f) continue;
            atomicAdd(&out[(size_t)k], a);
            atomicAdd(&out[(size_t)nv + k], b);
            atomicAdd(&out[(size_t)2 * nv + k], c);
            if (NC == 4) atomicAdd(&out[(size_t)3 * nv + k], d);
        }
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

    // order-preserving float <-> unsigned map, for the atomic bounding box
    __device__ __forceinline__ unsigned ford(float f)
    {
        unsigned i = __float_as_uint(f);
        return (i & 0x80000000u) ? ~i : (i | 0x80000000u);
    }
    __device__ __forceinline__ float funord(unsigned u)
    {
        unsigned i = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        return __uint_as_float(i);
    }

    __device__ __forceinline__ unsigned expand3(unsigned v)
    {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    }

    __global__ void k_morton(const float4 *__restrict__ r4, int n, const unsigned *__restrict__ bb,
                             unsigned *code, int *idx)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 p = r4[i];
        float q[3] = {p.x, p.y, p.z};
        unsigned m = 0;
        // a cube over the longest extent, 10 bits per axis
        float ext = 0.f;
#pragma unroll
        for (int c = 0; c < 3; ++c) ext = fmaxf(ext, funord(bb[3 + c]) - funord(bb[c]));
        float inv = 1024.f / fmaxf(ext, 1e-30f);
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            float lo = funord(bb[c]);
            unsigned v = (unsigned)fminf(fmaxf((q[c] - lo) * inv, 0.f), 1023.f);
            m |= expand3(v) << (2 - c);
        }
        code[i] = m; idx[i] = i;
    }

    __global__ void k_gather4(const float4 *__restrict__ src, const int *__restrict__ perm,
                              int n, float4 *dst, int *inv)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int o = perm[i];
        dst[i] = src[o];
        inv[o] = i;
    }

    __global__ void k_pack(const float *__restrict__ pp, int n, float4 *X)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        X[i] = make_float4(pp[i], pp[n + i], pp[2 * n + i], 0.f);
    }

    __global__ void k_bbox(const float4 *__restrict__ r4, int n, unsigned *bb)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float4 p = r4[i];
            float q[3] = {p.x, p.y, p.z};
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

    template <typename V, bool COUNT>
    __global__ void k_spring(const unsigned *__restrict__ key,
                             const V *__restrict__ val, float *lam,
                             const float4 *__restrict__ X, int ns, int n,
                             const unsigned *__restrict__ tbl,
                             float at, float iden, float *dx)
    {
        const int NC = COUNT ? 4 : 3;
        __shared__ float w[(COUNT ? 4 : 3) * WSIZE];
        __shared__ float sh_rest[DCAP];
        if (sizeof(V) == 4 && threadIdx.x < DCAP)
            sh_rest[threadIdx.x] = __uint_as_float(tbl[threadIdx.x]);
        for (int i = threadIdx.x; i < WSIZE; i += blockDim.x)
        {
#pragma unroll
            for (int c = 0; c < NC; ++c) w[c * WSIZE + i] = 0.f;
        }
        int first = blockIdx.x * (blockDim.x * SPP);
        int wbase = (int)(key[first < ns ? first : ns - 1]) & ~((1 << SORTLO) - 1);
        __syncthreads();
        int base = blockIdx.x * (blockDim.x * SPP) + threadIdx.x;
#pragma unroll
        for (int q = 0; q < SPP; ++q)
        {
            int s = base + q * blockDim.x;
            if (s >= ns) break;
            const unsigned long long e = (unsigned long long)__ldcs(&val[s]);
            const int ia = (int)__ldcs(&key[s]);
            int ib;
            float L;
            if (sizeof(V) == 4)
            {
                ib = ia + (int)((unsigned)e >> DBITS);
                L = sh_rest[(unsigned)e & (DCAP - 1)];
            }
            else
            {
                ib = (int)(unsigned)e;
                L = __uint_as_float((unsigned)(e >> 32));
            }
            float4 pa = X[ia], pb = X[ib];
            float ux = pa.x - pb.x, uy = pa.y - pb.y, uz = pa.z - pb.z;
            float r = sqrtf(ux * ux + uy * uy + uz * uz);
            float cx = 0.f, cy = 0.f, cz = 0.f;
            float lj = COUNT ? 0.f : lam[s];
            if (r > 0.f)
            {
                float ir = 1.f / r;
                float nx = ux * ir, ny = uy * ir, nz = uz * ir;
                float dl = (-(r - L) - at * lj) * iden;
                lam[s] = lj + dl;
                cx = dl * nx; cy = dl * ny; cz = dl * nz;
            }
            else if (COUNT) lam[s] = 0.f;
            else continue;
            deposit<NC>(ia, wbase, cx, cy, cz, w, dx, n);
            deposit<NC>(ib, wbase, -cx, -cy, -cz, w, dx, n);
        }
        __syncthreads();
        flush<NC>(w, wbase, dx, n);
    }

    template <bool FIRST>
    __global__ void k_apply(float *__restrict__ dx, float *__restrict__ scale,
                            int n, float4 *X, float relax)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float sc;
        if (FIRST)
        {
            float c = dx[(size_t)3 * n + i];
            sc = (c > 0.f) ? (relax / c) : 0.f;
            scale[i] = sc;
        }
        else sc = scale[i];
        float4 p = X[i];
        float d0 = dx[i], d1 = dx[(size_t)n + i], d2 = dx[(size_t)2 * n + i];
        dx[i] = 0.f; dx[(size_t)n + i] = 0.f; dx[(size_t)2 * n + i] = 0.f;
        X[i] = make_float4(p.x + sc * d0, p.y + sc * d1, p.z + sc * d2, 0.f);
    }

    __global__ void k_out_perm(const float4 *__restrict__ X, const int *__restrict__ inv,
                               int n, float *op)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 a = X[inv[i]];
        op[i] = a.x; op[n + i] = a.y; op[2 * n + i] = a.z;
    }

    // One record per spring: key = lower renumbered endpoint; value =
    // (upper - lower) << DBITS | rest-length code (32-bit record, when the
    // distinct rest lengths fit the table and the indices fit), else
    // rest-length bits << 32 | upper (64-bit record).
    template <typename V>
    __global__ void k_semit(const int *__restrict__ sa, const int *__restrict__ sb,
                            const float *__restrict__ rest, const int *__restrict__ inv,
                            int ns, const unsigned *__restrict__ tbl,
                            unsigned *key, V *val)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= ns) return;
        int a = inv[__ldcs(&sa[s])], b = inv[__ldcs(&sb[s])];
        int lo = min(a, b), hi = max(a, b);
        key[s] = (unsigned)lo;
        const unsigned L = __float_as_uint(__ldcs(&rest[s]));
        if (sizeof(V) == 4)
            val[s] = (V)(((unsigned)(hi - lo) << DBITS) | dict_code(L, tbl));
        else
            val[s] = (V)(((unsigned long long)L << 32) | (unsigned)hi);
    }

    class SolveConstraintXpbd
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<int, py::array::c_style> spring,
                   py::array_t<float, py::array::c_style> rest_len,
                   float stiff,
                   float dt,
                   int num_iters,
                   float relax)
        {
            auto bp = par_p.request(), bs = spring.request(), br = rest_len.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bs.ndim != 2 || bs.shape[0] != 2)
                throw std::runtime_error("spring must have shape (2, num_springs)");
            if (br.ndim != 1 || br.shape[0] != bs.shape[1])
                throw std::runtime_error("rest_len must have shape (num_springs,)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            num_springs_ = static_cast<int>(bs.shape[1]);
            stiff_ = stiff;
            dt_ = dt;
            num_iters_ = num_iters;
            relax_ = relax;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t sbytes = sizeof(int) * 2 * num_springs_;
            const size_t rbytes = sizeof(float) * num_springs_;
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_spring_, sbytes), "cudaMalloc spring");
            ck(cudaMalloc(&d_rest_len_, rbytes), "cudaMalloc rest_len");
            ck(cudaMalloc(&d_o_p_, pbytes), "cudaMalloc o_p");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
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

        ~SolveConstraintXpbd()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_spring_);
            cudaFree(d_rest_len_);
            cudaFree(d_o_p_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0, num_springs_ = 0;
        float stiff_ = 0.0f, dt_ = 0.0f;
        int num_iters_ = 0;
        float relax_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;
        // Input device buffer, laid out exactly as spring: int32,
        // (2, num_springs), row-major (row 0 = a_s, row 1 = b_s). compute()
        // may overwrite it.
        int *d_spring_ = nullptr;
        // Input device buffer, laid out exactly as rest_len: float32,
        // (num_springs,). compute() may overwrite it.
        float *d_rest_len_ = nullptr;

        // Output device buffer, laid out exactly as o_p: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;
            s_ = num_springs_;
            const size_t np = (size_t)n_, ns = (size_t)s_;
            const size_t v4 = np * sizeof(float4);
            ck(cudaMalloc(&d_dx_, 4 * np * sizeof(float)), "malloc dx");
            ck(cudaMalloc(&d_X_, v4), "malloc X");
            ck(cudaMalloc(&d_scr4_, v4), "malloc packed input");
            ck(cudaMalloc(&d_scale_, np * sizeof(float)), "malloc scale");
            ck(cudaMalloc(&d_lam_, ns * sizeof(float)), "malloc lam");
            hot_bytes_ = ns * sizeof(float);
            ck(cudaMalloc(&d_code_, np * sizeof(unsigned)), "malloc code");
            ck(cudaMalloc(&d_code2_, np * sizeof(unsigned)), "malloc code2");
            ck(cudaMalloc(&d_idx_, np * sizeof(int)), "malloc idx");
            ck(cudaMalloc(&d_perm_, np * sizeof(int)), "malloc perm");
            ck(cudaMalloc(&d_inv_, np * sizeof(int)), "malloc inv");
            ck(cudaMalloc(&d_skey_, ns * sizeof(unsigned)), "malloc skey");
            ck(cudaMalloc(&d_sval_, ns * sizeof(unsigned long long)), "malloc sval");
            ck(cudaMalloc(&d_sval2_, ns * sizeof(unsigned long long)), "malloc sval2");
            ck(cudaMalloc(&d_dict_, (DCAP + 1) * sizeof(unsigned)), "malloc rest table");
            ck(cudaMallocHost(&h_flag_, sizeof(int)), "malloc host flag");
            ck(cudaMalloc(&d_skey2_, ns * sizeof(unsigned)), "malloc skey2");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(unsigned)), "malloc bb");
            // size queries only: with a null buffer cub launches nothing
            size_t b1 = 0, b2 = 0, b3 = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, b1, (const unsigned *)nullptr,
                                            (unsigned *)nullptr, (const int *)nullptr,
                                            (int *)nullptr, n_);
            cub::DeviceRadixSort::SortPairs(nullptr, b2, (const unsigned *)nullptr,
                                            (unsigned *)nullptr,
                                            (const unsigned *)nullptr,
                                            (unsigned *)nullptr, s_);
            cub::DeviceRadixSort::SortPairs(nullptr, b3, (const unsigned *)nullptr,
                                            (unsigned *)nullptr,
                                            (const unsigned long long *)nullptr,
                                            (unsigned long long *)nullptr, s_);
            cub_bytes_ = b1 > b2 ? b1 : b2;
            cub_bytes_ = cub_bytes_ > b3 ? cub_bytes_ : b3;
            ck(cudaMalloc(&d_cub_, cub_bytes_), "malloc cub temp");
        }

        void compute()
        {
            const int nv = n_, ns = s_;
            const int gv = (nv + VB - 1) / VB, gs = (ns + TB - 1) / TB;
            const int gsp = (ns + TB * SPP - 1) / (TB * SPP);
            const float at = 1.f / (stiff_ * dt_ * dt_);
            const float iden = 1.f / (2.f + at);
            const int *d_sa = d_spring_;
            const int *d_sb = d_spring_ + (size_t)ns;
            if (nv == 0) return;
            if (ns == 0)
            {
                ck(cudaMemcpyAsync(d_o_p_, d_par_p_, 3 * (size_t)nv * sizeof(float),
                                   cudaMemcpyDeviceToDevice), "copy positions");
                return;
            }

            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned)), "bb lo");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 3 * sizeof(unsigned)), "bb hi");
            k_pack<<<gv, VB>>>(d_par_p_, nv, d_scr4_);
            k_bbox<<<RG, RB>>>(d_scr4_, nv, d_bb_);
            k_morton<<<gv, VB>>>(d_scr4_, nv, d_bb_, d_code_, d_idx_);
            cub::DeviceRadixSort::SortPairs(d_cub_, cub_bytes_, d_code_, d_code2_,
                                            d_idx_, d_perm_, nv);
            // table of the distinct rest lengths; read back once the particle
            // sort above has been queued, so the GPU stays busy meanwhile
            ck(cudaMemsetAsync(d_dict_, 0xff, DCAP * sizeof(unsigned)), "clear rest table");
            ck(cudaMemsetAsync(d_dict_ + DCAP, 0, sizeof(unsigned)), "clear table overflow");
            k_restdict<<<RG, RB>>>(d_rest_len_, ns, d_dict_, (int *)(d_dict_ + DCAP));
            k_gather4<<<gv, VB>>>(d_scr4_, d_perm_, nv, d_X_, d_inv_);
            ck(cudaMemcpy(h_flag_, d_dict_ + DCAP, sizeof(int), cudaMemcpyDeviceToHost),
               "D2H rest table verdict");
            pack_ = (*h_flag_ == 0) && ((long long)nv <= (1LL << (32 - DBITS)));
            int bits = 1;
            while ((1LL << bits) < (long long)nv) ++bits;
            if (pack_)
            {
                unsigned *v = (unsigned *)d_sval_, *v2 = (unsigned *)d_sval2_;
                k_semit<unsigned><<<gs, TB>>>(d_sa, d_sb, d_rest_len_, d_inv_, ns, d_dict_,
                                              d_skey_, v);
                size_t bytes = cub_bytes_;
                cub::DeviceRadixSort::SortPairs(d_cub_, bytes, d_skey_, d_skey2_, v, v2, ns,
                                                SORTLO, bits);
            }
            else
            {
                k_semit<unsigned long long><<<gs, TB>>>(d_sa, d_sb, d_rest_len_, d_inv_, ns,
                                                        d_dict_, d_skey_, d_sval_);
                size_t bytes = cub_bytes_;
                cub::DeviceRadixSort::SortPairs(d_cub_, bytes, d_skey_, d_skey2_, d_sval_,
                                                d_sval2_, ns, SORTLO, bits);
            }

            ck(cudaMemsetAsync(d_dx_, 0, 4 * (size_t)nv * sizeof(float)), "clear dx");

            // keep the multipliers resident in L2 across the iterations
            {
                int dev = 0, pmax = 0;
                ck(cudaGetDevice(&dev), "get device");
                ck(cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, dev),
                   "persist max");
                persist_max_ = (size_t)pmax;
                if (hot_bytes_ <= persist_max_)
                    ck(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, hot_bytes_),
                       "persist limit");
            }
            if (hot_bytes_ <= persist_max_)
            {
                cudaStreamAttrValue av = {};
                av.accessPolicyWindow.base_ptr = d_lam_;
                av.accessPolicyWindow.num_bytes = (size_t)s_ * sizeof(float);
                av.accessPolicyWindow.hitRatio = 1.f;
                av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
                cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &av);
            }

            for (int it = 0; it < num_iters_; ++it)
            {
                if (pack_)
                {
                    const unsigned *v = (const unsigned *)d_sval2_;
                    if (it == 0)
                        k_spring<unsigned, true><<<gsp, TB>>>(d_skey2_, v, d_lam_, d_X_, ns, nv,
                                                              d_dict_, at, iden, d_dx_);
                    else
                        k_spring<unsigned, false><<<gsp, TB>>>(d_skey2_, v, d_lam_, d_X_, ns, nv,
                                                               d_dict_, at, iden, d_dx_);
                }
                else
                {
                    if (it == 0)
                        k_spring<unsigned long long, true><<<gsp, TB>>>(
                            d_skey2_, d_sval2_, d_lam_, d_X_, ns, nv, d_dict_, at, iden, d_dx_);
                    else
                        k_spring<unsigned long long, false><<<gsp, TB>>>(
                            d_skey2_, d_sval2_, d_lam_, d_X_, ns, nv, d_dict_, at, iden, d_dx_);
                }
                if (it == 0) k_apply<true><<<gv, VB>>>(d_dx_, d_scale_, nv, d_X_, relax_);
                else k_apply<false><<<gv, VB>>>(d_dx_, d_scale_, nv, d_X_, relax_);
            }

            if (hot_bytes_ <= persist_max_)
            {
                cudaStreamAttrValue av = {};
                av.accessPolicyWindow.num_bytes = 0;
                cudaStreamSetAttribute(0, cudaStreamAttributeAccessPolicyWindow, &av);
            }
            k_out_perm<<<gv, VB>>>(d_X_, d_inv_, nv, d_o_p_);
        }

        void release()
        {
            for (void **p : {(void **)&d_dx_, (void **)&d_X_, (void **)&d_scale_,
                             (void **)&d_lam_, (void **)&d_sval_,
                             (void **)&d_sval2_, (void **)&d_code_,
                             (void **)&d_code2_, (void **)&d_idx_, (void **)&d_perm_,
                             (void **)&d_inv_, (void **)&d_scr4_, (void **)&d_skey_,
                             (void **)&d_skey2_,
                             (void **)&d_bb_, (void **)&d_cub_, (void **)&d_dict_})
            {
                if (*p) { cudaFree(*p); *p = nullptr; }
            }
            if (h_flag_) { cudaFreeHost(h_flag_); h_flag_ = nullptr; }
            if (persist_max_) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
        }

        int n_ = 0, s_ = 0;
        float *d_dx_ = nullptr, *d_scale_ = nullptr;
        float *d_lam_ = nullptr;
        unsigned long long *d_sval_ = nullptr, *d_sval2_ = nullptr;
        unsigned *d_dict_ = nullptr;
        int *h_flag_ = nullptr;
        bool pack_ = true;
        float4 *d_X_ = nullptr, *d_scr4_ = nullptr;
        unsigned *d_code_ = nullptr, *d_code2_ = nullptr, *d_skey_ = nullptr;
        unsigned *d_skey2_ = nullptr, *d_bb_ = nullptr;
        int *d_idx_ = nullptr, *d_perm_ = nullptr, *d_inv_ = nullptr;
        void *d_cub_ = nullptr;
        size_t hot_bytes_ = 0, persist_max_ = 0;
        size_t cub_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(solve_constraint_xpbd_ref, m)
{
    m.doc() = "pybind11 + CUDA: an XPBD mass-spring constraint solve";

    py::class_<ref_impl::SolveConstraintXpbd>(m, "SolveConstraintXpbd")
        .def(py::init<>())
        .def("input", &ref_impl::SolveConstraintXpbd::input,
             py::arg("par_p"), py::arg("spring"), py::arg("rest_len"), py::arg("stiff"), py::arg("dt"),
             py::arg("num_iters"), py::arg("relax"),
             "Input the predicted particle positions par_p, the spring "
             "endpoints spring and rest lengths rest_len and the scalar "
             "parameters, copy the arrays to the device, keep the scalars, and"
             " allocate.")
        .def("exec", &ref_impl::SolveConstraintXpbd::exec,
             "Run the XPBD constraint solve on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::SolveConstraintXpbd::output,
             py::arg("o_p"),
             "Output the solved positions back into a numpy array.");
}
