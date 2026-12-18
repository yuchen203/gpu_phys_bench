#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Runs one implicit integration step of a mass-spring system, solved by
    // projective dynamics: alternate a local step, which projects every spring
    // onto the separation it prefers, with a global step, which advances the
    // particles by one Chebyshev-accelerated Jacobi sweep of a fixed linear
    // system. The local projection, the sweep, the acceleration and the
    // iteration count are specified in the task description; this block only
    // pins the array formats. Nothing constrains how the springs are gathered
    // onto the particles, what is built once from the matrix, or how the system
    // is stored internally.
    //
    // --- input format ------------------------------------------------------
    // All arrays are C-contiguous:
    //
    //   par_x     float32, shape (3, num_particles): particle positions, the
    //             component as the leading axis
    //   par_v     float32, shape (3, num_particles): particle velocities
    //   spring    int32,   shape (2, num_springs): row 0 is a_s, row 1 is b_s,
    //             the two particle indices of each spring
    //   rest_len  float32, shape (num_springs,): the preferred separation of
    //             each spring
    //
    // The particle count is inferred from par_x, and the spring count from
    // spring. The scalars are the stiffness stiff, the timestep dt, the number
    // of local/global iterations num_iters, the spectral radius rho of the
    // Jacobi iteration, the under-relaxation factor relax, and cheb_start, the
    // iteration at which the Chebyshev weighting begins.
    //
    // --- output format -----------------------------------------------------
    // The particle positions o_x and velocities o_v after the step, each float32
    // of shape (3, num_particles), in the same particle order as the input. Nothing is
    // written to disk: the caller supplies the destination arrays and output()
    // fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // ---------------------------------------------------------------------
    // Layout. Particles are renumbered along a Morton curve of their starting
    // positions; the springs become a CSR adjacency (both directions) over the
    // renumbered particles, so each Jacobi sweep is a gather with no atomics:
    // GROUP threads per particle walk its neighbour list. A neighbour entry is
    // the neighbour's index with the spring's rest length packed into the
    // spare high bits as an index into a table of the distinct rest lengths;
    // if they do not fit (more distinct values than table slots), the rest
    // lengths are stored alongside (nbrf) instead. x.w carries diag.
    // ---------------------------------------------------------------------

    static const int TB = 256;  // threads per block

    // Order-preserving float <-> unsigned map for atomic min/max.
    __device__ __forceinline__ unsigned ord_f(float f)
    {
        unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    __device__ __forceinline__ float unord_f(unsigned u)
    {
        unsigned v = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        return __uint_as_float(v);
    }

    __global__ void k_bbox_init(unsigned *mn, unsigned *mx)
    {
        if (threadIdx.x < 3) { mn[threadIdx.x] = 0xffffffffu; mx[threadIdx.x] = 0u; }
    }

    __global__ void k_bbox(const float *__restrict__ x, int n, unsigned *mn, unsigned *mx)
    {
        __shared__ unsigned smn[3], smx[3];
        if (threadIdx.x < 3) { smn[threadIdx.x] = 0xffffffffu; smx[threadIdx.x] = 0u; }
        __syncthreads();
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n)
            for (int c = 0; c < 3; ++c)
            {
                unsigned u = ord_f(x[(size_t)c * n + i]);
                atomicMin(&smn[c], u); atomicMax(&smx[c], u);
            }
        __syncthreads();
        if (threadIdx.x < 3)
        {
            atomicMin(&mn[threadIdx.x], smn[threadIdx.x]);
            atomicMax(&mx[threadIdx.x], smx[threadIdx.x]);
        }
    }

    __device__ __forceinline__ unsigned spread10(unsigned a)
    {
        a &= 0x3ffu;
        a = (a | (a << 16)) & 0x030000FFu;
        a = (a | (a << 8)) & 0x0300F00Fu;
        a = (a | (a << 4)) & 0x030C30C3u;
        a = (a | (a << 2)) & 0x09249249u;
        return a;
    }

    // 24-bit Morton code of each starting position within the bounding box.
    __global__ void k_morton(const float *__restrict__ x, int n,
                             const unsigned *__restrict__ mn, const unsigned *__restrict__ mx,
                             unsigned *key, unsigned *val)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        unsigned q[3];
        for (int c = 0; c < 3; ++c)
        {
            float lo = unord_f(mn[c]), hi = unord_f(mx[c]);
            float t = (x[(size_t)c * n + i] - lo) / fmaxf(hi - lo, 1e-20f);
            q[c] = min(255u, (unsigned)(t * 255.0f));
        }
        key[i] = spread10(q[0]) | (spread10(q[1]) << 1) | (spread10(q[2]) << 2);
        val[i] = (unsigned)i;
    }

    __global__ void k_invert(const unsigned *__restrict__ perm, int *where, int n)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k < n) where[perm[k]] = k;
    }

    // Open-addressing table of the distinct rest lengths (as bit patterns).
    static const unsigned REST_EMPTY = 0xffffffffu;

    __device__ __forceinline__ unsigned rest_hash(unsigned k)
    {
        k ^= k >> 16; k *= 0x7feb352du;
        k ^= k >> 15; k *= 0x846ca68bu;
        k ^= k >> 16;
        return k;
    }

    __device__ __forceinline__ unsigned rest_intern(unsigned *tab, unsigned mask,
                                                    unsigned bits, unsigned *over)
    {
        unsigned h = rest_hash(bits) & mask;
        for (unsigned p = 0; p <= mask; ++p)
        {
            unsigned cur = __ldg(&tab[h]);
            if (cur == bits) return h;
            if (cur == REST_EMPTY)
            {
                unsigned old = atomicCAS(&tab[h], REST_EMPTY, bits);
                if (old == REST_EMPTY || old == bits) return h;
            }
            h = (h + 1) & mask;
        }
        *over = 1u;
        return 0u;
    }

    __device__ __forceinline__ unsigned rest_lookup(const unsigned *__restrict__ tab,
                                                    unsigned mask, unsigned bits)
    {
        unsigned h = rest_hash(bits) & mask;
        for (unsigned p = 0; p <= mask; ++p)
        {
            unsigned cur = __ldg(&tab[h]);
            if (cur == bits || cur == REST_EMPTY) return h;
            h = (h + 1) & mask;
        }
        return 0u;
    }

    // Insert every rest length into the table (one lane per distinct value
    // per warp); sets *over if the table fills up.
    __global__ void k_intern(const float *__restrict__ rest, int s_n,
                             unsigned *tab, unsigned tmask, unsigned *over)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        bool ok = s < s_n;
        unsigned bits = ok ? __float_as_uint(rest[s]) : REST_EMPTY;
        unsigned okmask = __ballot_sync(0xffffffffu, ok);
        unsigned peers = __match_any_sync(0xffffffffu, bits) & okmask;
        if ((int)(threadIdx.x & 31u) == __ffs(peers) - 1)
            rest_intern(tab, tmask, bits, over);
    }

    // Per spring: renumbered endpoints with the rest-length code in the high
    // bits (sp), and each particle's spring count (deg).
    __global__ void k_degree(const int *__restrict__ sa, const int *__restrict__ sb,
                             const float *__restrict__ rest,
                             const int *__restrict__ where, int s_n, int *deg,
                             const unsigned *__restrict__ tab, unsigned tmask,
                             unsigned idxbits, uint2 *sp)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= s_n) return;
        int a = where[sa[s]], b = where[sb[s]];
        atomicAdd(&deg[a], 1);
        atomicAdd(&deg[b], 1);
        unsigned code = rest_lookup(tab, tmask, __float_as_uint(rest[s])) << idxbits;
        sp[s] = make_uint2((unsigned)a | code, (unsigned)b | code);
    }

    // Scatter each spring into both endpoints' CSR rows, for endpoints in
    // [lo, hi) (the rows are filled in slabs to keep the atomics local).
    __global__ void k_fill(const uint2 *__restrict__ sp,
                           const float *__restrict__ rest, unsigned idxmask,
                           int s_n, int *cursor, unsigned *nbr, float *nbrf,
                           const unsigned *__restrict__ over, int lo, int hi)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= s_n) return;
        uint2 e = sp[s];
        int a = (int)(e.x & idxmask), b = (int)(e.y & idxmask);
        bool esc = (*over != 0u);
        float r = esc ? rest[s] : 0.f;
        if (a >= lo && a < hi)
        {
            int p = atomicAdd(&cursor[a], 1);
            nbr[p] = e.y;
            if (esc) nbrf[p] = r;
        }
        if (b >= lo && b < hi)
        {
            int p = atomicAdd(&cursor[b], 1);
            nbr[p] = e.x;
            if (esc) nbrf[p] = r;
        }
    }

    // x_0 = x_-1 = y (Morton order), x.w = diag = 1/dt^2 + stiff deg,
    // b = y / dt^2.
    __global__ void k_init(const float *__restrict__ px, const float *__restrict__ pv,
                           const unsigned *__restrict__ perm,
                           int n, float dt, float inv_dt2, float stiff,
                           const int *__restrict__ offs,
                           float *b, float4 *xcur, float4 *xprev)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int o = (int)perm[i];
        int deg = offs[i + 1] - offs[i];
        float di = inv_dt2 + stiff * (float)deg;
        float4 yi = make_float4(px[o] + dt * pv[o],
                                px[n + o] + dt * pv[n + o],
                                px[2 * n + o] + dt * pv[2 * n + o], di);
        xcur[i] = yi;
        xprev[i] = yi;
        b[3 * i + 0] = yi.x * inv_dt2;
        b[3 * i + 1] = yi.y * inv_dt2;
        b[3 * i + 2] = yi.z * inv_dt2;
    }

    // One iteration: local step + Jacobi sweep + under-relaxation + Chebyshev
    // weighting, GROUP threads per particle. Each neighbour j contributes
    // p_s + x_j = w (x_i - x_j) + x_j with w = rest / r (0 for r = 0).
    template <int GROUP>
    __global__ __launch_bounds__(TB) void k_iter(
        const float4 *__restrict__ xcur, const float4 *xprev,
        float4 *xnext, const float *__restrict__ b,
        const int *__restrict__ offs, const unsigned *__restrict__ nbr,
        const float *__restrict__ nbrf, const unsigned *__restrict__ tab,
        unsigned idxmask, unsigned idxbits,
        const unsigned *__restrict__ over,
        int n, float stiff, float relax, float omega)
    {
        const int t = blockIdx.x * blockDim.x + threadIdx.x;
        const int i = t / GROUP;
        const int lane = t % GROUP;
        const unsigned mask = ((1u << GROUP) - 1u) << (threadIdx.x & (32 - GROUP));
        if (i >= n) return;

        const float4 xi = xcur[i];
        const int beg = offs[i], end = offs[i + 1];

        float sx = 0.f, sy = 0.f, sz = 0.f;
#define PD_ROW(GET_REST)                                                     \
        _Pragma("unroll 2")                                                  \
        for (int e = beg + lane; e < end; e += GROUP)                        \
        {                                                                    \
            unsigned ne = nbr[e];                                            \
            float rl = (GET_REST);                                           \
            float4 xj = __ldg(&xcur[ne & idxmask]);                          \
            float dx = xi.x - xj.x, dy = xi.y - xj.y, dz = xi.z - xj.z;      \
            float r2 = dx * dx + dy * dy + dz * dz;                          \
            float w = (r2 > 0.f) ? rl * rsqrtf(r2) : 0.f;                    \
            sx += w * dx + xj.x;                                             \
            sy += w * dy + xj.y;                                             \
            sz += w * dz + xj.z;                                             \
        }
        if (*over == 0u) { PD_ROW(__uint_as_float(__ldg(&tab[ne >> idxbits]))) }
        else             { PD_ROW(nbrf[e]) }
#undef PD_ROW
        for (int m = 1; m < GROUP; m <<= 1)
        {
            sx += __shfl_xor_sync(mask, sx, m);
            sy += __shfl_xor_sync(mask, sy, m);
            sz += __shfl_xor_sync(mask, sz, m);
        }
        if (lane) return;

        const float di = xi.w;
        float jx = (b[3 * i + 0] + stiff * sx) / di;
        float jy = (b[3 * i + 1] + stiff * sy) / di;
        float jz = (b[3 * i + 2] + stiff * sz) / di;

        float rx = xi.x + relax * (jx - xi.x);
        float ry = xi.y + relax * (jy - xi.y);
        float rz = xi.z + relax * (jz - xi.z);

        const float4 xp = xprev[i];
        xnext[i] = make_float4(omega * (rx - xp.x) + xp.x,
                               omega * (ry - xp.y) + xp.y,
                               omega * (rz - xp.z) + xp.z, di);
    }

    // Outputs in input particle order: x and (x - x_start) / dt.
    __global__ void k_final(const float4 *__restrict__ xcur,
                            const int *__restrict__ where,
                            const float *__restrict__ px,
                            int n, float inv_dt, float *ox, float *ov)
    {
        int o = blockIdx.x * blockDim.x + threadIdx.x;
        if (o >= n) return;
        float4 xi = xcur[where[o]];
        float c[3] = {xi.x, xi.y, xi.z};
        for (int k = 0; k < 3; ++k)
        {
            float s = px[(size_t)k * n + o];
            ox[(size_t)k * n + o] = c[k];
            ov[(size_t)k * n + o] = (c[k] - s) * inv_dt;
        }
    }

    class MassSpringPd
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
                   float dt,
                   int num_iters,
                   float rho,
                   float relax,
                   int cheb_start)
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
            dt_ = dt;
            num_iters_ = num_iters;
            rho_ = rho;
            relax_ = relax;
            cheb_start_ = cheb_start;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t sbytes = sizeof(int) * 2 * num_springs_;
            const size_t rbytes = sizeof(float) * num_springs_;
            ck(cudaMalloc(&d_par_x_, pbytes), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_v_, pbytes), "cudaMalloc par_v");
            ck(cudaMalloc(&d_spring_, sbytes), "cudaMalloc spring");
            ck(cudaMalloc(&d_rest_len_, rbytes), "cudaMalloc rest_len");
            ck(cudaMalloc(&d_o_x_, pbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_v_, pbytes), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_x_, bx.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_v_, bv.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_v");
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
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bx.ptr, d_o_x_, bytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~MassSpringPd()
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
        float stiff_ = 0.0f, dt_ = 0.0f;
        int num_iters_ = 0;
        float rho_ = 0.0f, relax_ = 0.0f;
        int cheb_start_ = 0;

        // Input device buffers, laid out exactly as the input arrays,
        // row-major. compute() may overwrite them.
        // par_x and par_v: float32, (3, num_particles).
        float *d_par_x_ = nullptr;
        float *d_par_v_ = nullptr;
        // spring: int32, (2, num_springs); row 0 = a_s, row 1 = b_s.
        int *d_spring_ = nullptr;
        // rest_len: float32, (num_springs,).
        float *d_rest_len_ = nullptr;

        // Output device buffers, laid out exactly as o_x and o_v: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;  // short aliases
            s_ = num_springs_;

            const size_t np = (size_t)n_, ns = (size_t)s_;
            ck(cudaMalloc(&d_deg_, (np + 1) * sizeof(int)), "malloc deg");
            ck(cudaMalloc(&d_offs_, (np + 1) * sizeof(int)), "malloc offs");
            ck(cudaMalloc(&d_cursor_, (np + 1) * sizeof(int)), "malloc cursor");
            idxbits_ = 1;
            while (idxbits_ < 32 && (1u << idxbits_) < (unsigned)n_) ++idxbits_;
            unsigned cbits = 32u - idxbits_;
            if (cbits > 16u) cbits = 16u;
            idxmask_ = (idxbits_ >= 32) ? 0xffffffffu : ((1u << idxbits_) - 1u);
            tmask_ = (1u << cbits) - 1u;
            ck(cudaMalloc(&d_nbr_, 2 * ns * sizeof(unsigned)), "malloc nbr");
            ck(cudaMalloc(&d_nbrf_, 2 * ns * sizeof(float)), "malloc nbrf");
            ck(cudaMalloc(&d_tab_, (size_t)(tmask_ + 1) * sizeof(unsigned)), "malloc rest tab");
            ck(cudaMalloc(&d_over_, sizeof(unsigned)), "malloc overflow");
            ck(cudaMalloc(&d_sp_, ns * sizeof(uint2)), "malloc springs");
            ck(cudaMalloc(&d_b_, 3 * np * sizeof(float)), "malloc b");
            for (int k = 0; k < 2; ++k)
                ck(cudaMalloc(&d_x_[k], np * sizeof(float4)), "malloc x");
            ck(cudaMalloc(&d_where_, np * sizeof(int)), "malloc where");
            ck(cudaMalloc(&d_pk_, np * sizeof(unsigned)), "malloc pkey");
            ck(cudaMalloc(&d_pk2_, np * sizeof(unsigned)), "malloc pkey2");
            ck(cudaMalloc(&d_pi_, np * sizeof(unsigned)), "malloc pidx");
            ck(cudaMalloc(&d_perm_, np * sizeof(unsigned)), "malloc perm");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(unsigned)), "malloc bbox");

            // size queries only: with a null buffer cub launches nothing
            size_t sb = 0, rb = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, sb, d_deg_, d_offs_, n_ + 1);
            cub::DeviceRadixSort::SortPairs(nullptr, rb, d_pk_, d_pk2_, d_pi_, d_perm_, n_, 0, 24);
            scan_bytes_ = sb > rb ? sb : rb;
            ck(cudaMalloc(&d_scan_, scan_bytes_), "malloc cub tmp");
        }

        void compute()
        {
            const int *d_sa = d_spring_, *d_sb = d_spring_ + s_;

            if (n_ == 0) return;
            // stream and L2 persistence configuration (keeps the neighbour
            // lists resident across the iterations): set up here, not in allocate()
            if (!st_)
            {
                ck(cudaStreamCreate(&st_), "create stream");
                int dev = 0, apw = 0, pl2 = 0;
                ck(cudaGetDevice(&dev), "get device");
                ck(cudaDeviceGetAttribute(&apw, cudaDevAttrMaxAccessPolicyWindowSize, dev),
                   "access policy window size");
                ck(cudaDeviceGetAttribute(&pl2, cudaDevAttrMaxPersistingL2CacheSize, dev),
                   "persisting L2 size");
                apw_max_ = (size_t)apw;
                persist_ = (size_t)pl2;
                if (persist_ > PERSIST_CAP) persist_ = PERSIST_CAP;
            }
            ck(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_),
               "persisting L2 limit");
            {
                cudaAccessPolicyWindow w = {};
                w.base_ptr = d_nbr_;
                w.num_bytes = 2ull * (size_t)s_ * sizeof(unsigned);
                if (w.num_bytes > (size_t)apw_max_) w.num_bytes = apw_max_;
                w.hitRatio = (float)persist_ / (float)w.num_bytes;
                if (w.hitRatio > 1.f) w.hitRatio = 1.f;
                w.hitProp = cudaAccessPropertyPersisting;
                w.missProp = cudaAccessPropertyStreaming;
                cudaStreamAttrValue v;
                v.accessPolicyWindow = w;
                cudaStreamSetAttribute(st_, cudaStreamAttributeAccessPolicyWindow, &v);
            }

            const float inv_dt2 = 1.f / (dt_ * dt_);
            const int gs = (s_ + TB - 1) / TB;
            const int gn = (n_ + TB - 1) / TB;
            const int gi = (GROUP * n_ + TB - 1) / TB;

            // Setup: renumber, intern the rest lengths, build the CSR rows.
            k_bbox_init<<<1, 32, 0, st_>>>(d_bb_, d_bb_ + 3);
            k_bbox<<<gn, TB, 0, st_>>>(d_par_x_, n_, d_bb_, d_bb_ + 3);
            k_morton<<<gn, TB, 0, st_>>>(d_par_x_, n_, d_bb_, d_bb_ + 3, d_pk_, d_pi_);
            cub::DeviceRadixSort::SortPairs(d_scan_, scan_bytes_, d_pk_, d_pk2_,
                                            d_pi_, d_perm_, n_, 0, 24, st_);
            k_invert<<<gn, TB, 0, st_>>>(d_perm_, d_where_, n_);

            ck(cudaMemsetAsync(d_deg_, 0, (size_t)(n_ + 1) * sizeof(int), st_), "memset deg");
            ck(cudaMemsetAsync(d_tab_, 0xff, (size_t)(tmask_ + 1) * sizeof(unsigned), st_),
               "memset rest tab");
            ck(cudaMemsetAsync(d_over_, 0, sizeof(unsigned), st_), "memset overflow");
            if (s_ > 0)
            {
                k_intern<<<gs, TB, 0, st_>>>(d_rest_len_, s_, d_tab_, tmask_, d_over_);
                k_degree<<<gs, TB, 0, st_>>>(d_sa, d_sb, d_rest_len_, d_where_, s_, d_deg_,
                                             d_tab_, tmask_, idxbits_, d_sp_);
            }
            cub::DeviceScan::ExclusiveSum(d_scan_, scan_bytes_, d_deg_, d_offs_, n_ + 1, st_);
            ck(cudaMemcpyAsync(d_cursor_, d_offs_, (size_t)(n_ + 1) * sizeof(int),
                               cudaMemcpyDeviceToDevice, st_), "copy offs");
            const int SLABS = 3;
            const int slab = (n_ + SLABS - 1) / SLABS;
            for (int p = 0; p < SLABS && s_ > 0; ++p)
                k_fill<<<gs, TB, 0, st_>>>(d_sp_, d_rest_len_, idxmask_, s_, d_cursor_,
                                           d_nbr_, d_nbrf_, d_over_,
                                           p * slab, min(n_, (p + 1) * slab));
            k_init<<<gn, TB, 0, st_>>>(d_par_x_, d_par_v_, d_perm_, n_, dt_, inv_dt2, stiff_,
                                       d_offs_, d_b_, d_x_[0], d_x_[1]);

            // num_iters iterations; x_{k+1} overwrites x_{k-1} in place.
            int cur = 0, prev = 1;
            const float rho2 = rho_ * rho_;
            float omega = 1.f;
            for (int k = 0; k < num_iters_; ++k)
            {
                if (k < cheb_start_)       omega = 1.f;
                else if (k == cheb_start_) omega = 2.f / (2.f - rho2);
                else                       omega = 4.f / (4.f - rho2 * omega);

                k_iter<GROUP><<<gi, TB, 0, st_>>>(d_x_[cur], d_x_[prev], d_x_[prev], d_b_,
                                                  d_offs_, d_nbr_, d_nbrf_, d_tab_,
                                                  idxmask_, idxbits_, d_over_,
                                                  n_, stiff_, relax_, omega);
                int t = prev; prev = cur; cur = t;
            }

            k_final<<<gn, TB, 0, st_>>>(d_x_[cur], d_where_, d_par_x_, n_, 1.f / dt_,
                                        d_o_x_, d_o_v_);
        }

        void release()
        {
            void *ps[] = {d_deg_, d_offs_, d_cursor_, d_nbr_, d_b_,
                          d_x_[0], d_x_[1], d_scan_, d_where_,
                          d_pk_, d_pk2_, d_pi_, d_perm_, d_bb_,
                          d_nbrf_, d_tab_, d_over_, d_sp_};
            for (void *p : ps) if (p) cudaFree(p);
            if (st_) { cudaStreamDestroy(st_); st_ = nullptr; }
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
            cudaCtxResetPersistingL2Cache();
        }

        static constexpr int GROUP = 4;                  // threads per particle in k_iter
        static const size_t PERSIST_CAP = 16ull << 20;  // persisting L2 set-aside cap

        int n_ = 0, s_ = 0;
        int *d_deg_ = nullptr, *d_offs_ = nullptr, *d_cursor_ = nullptr;
        unsigned *d_nbr_ = nullptr;
        float *d_nbrf_ = nullptr;
        unsigned *d_tab_ = nullptr, *d_over_ = nullptr;
        uint2 *d_sp_ = nullptr;
        unsigned idxbits_ = 0, idxmask_ = 0, tmask_ = 0;
        float *d_b_ = nullptr;
        int *d_where_ = nullptr;
        unsigned *d_pk_ = nullptr, *d_pk2_ = nullptr, *d_pi_ = nullptr;
        unsigned *d_perm_ = nullptr, *d_bb_ = nullptr;
        float4 *d_x_[2] = {nullptr, nullptr};
        void *d_scan_ = nullptr;
        size_t scan_bytes_ = 0;
        cudaStream_t st_ = nullptr;
        size_t apw_max_ = 0, persist_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(mass_spring_pd_ref, m)
{
    m.doc() = "pybind11 + CUDA: one implicit mass-spring integration step solved "
              "by projective dynamics";

    py::class_<ref_impl::MassSpringPd>(m, "MassSpringPd")
        .def(py::init<>())
        .def("input", &ref_impl::MassSpringPd::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("spring"),
             py::arg("rest_len"), py::arg("stiff"), py::arg("dt"),
             py::arg("num_iters"), py::arg("rho"), py::arg("relax"),
             py::arg("cheb_start"),
             "Input the particle positions par_x and velocities par_v, the "
             "spring list spring and rest_len and the scalar parameters, copy "
             "the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::MassSpringPd::exec,
             "Run one projective-dynamics step on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::MassSpringPd::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
