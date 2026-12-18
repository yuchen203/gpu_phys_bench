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
    // Newton's method: drive the backward Euler residual to zero and report
    // the positions and velocities it converges to. The force law, the
    // residual, the Jacobian and the stopping criterion are specified in the
    // task description; this block only pins the array formats. Nothing
    // constrains how the forces are gathered, how the linear system is solved,
    // or how the system is stored internally.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_v are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_x[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //   par_v[c, n]  shape (3, num_particles): velocity of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //
    // The springs are an unordered list:
    //
    //   spring[e, s]   shape (2, num_springs), int32: the two particle
    //                  indices of spring s, row 0 = a_s and row 1 = b_s
    //   rest_len[s]    shape (num_springs,): the preferred separation of
    //                  spring s
    //
    // The particle count is inferred from par_x, and the spring count from
    // spring. The scalars are the stiffness stiff, the timestep dt, and the
    // convergence tolerance tol, which the residual must fall below relative
    // to its value at the starting point.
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
    // positions and kept as SoA rows; springs are stored as (i, j, rest) with
    // i = min endpoint and sorted by i, so a block's springs share a narrow
    // window [lo, lo + W) of near endpoints. The spring kernels reduce equal
    // i's within a warp, accumulate endpoints inside the window in shared
    // memory and flush it once, with global atomics for the rest.
    //
    // Solver. Newton on g(X) = (X - y) / dt^2 - acc(X) with an unpreconditioned
    // CG inner solve (relative tolerance INNER) of the Jacobian with the
    // transverse term clamped at zero, max(0, 1 - rest / r), so that it is
    // positive definite. Full Newton steps; the stopping test uses g recomputed
    // at the new X.
    // ---------------------------------------------------------------------

    static const int TB = 256;  // threads per block of the element-wise kernels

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

    // 30-bit Morton code of each starting position within the bounding box.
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
            q[c] = min(1023u, (unsigned)(t * 1023.0f));
        }
        key[i] = spread10(q[0]) | (spread10(q[1]) << 1) | (spread10(q[2]) << 2);
        val[i] = (unsigned)i;
    }

    __global__ void k_invert(const unsigned *__restrict__ perm, int *where, int n)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k < n) where[perm[k]] = k;
    }

    // A particle's position and velocity, 32 bytes, for single-sector gathers.
    struct __align__(32) PV { float4 p, v; };

    __global__ void k_pack(const float *__restrict__ x, const float *__restrict__ v, PV *pv, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        PV r;
        r.p = make_float4(x[i], x[n + i], x[2 * n + i], 0.f);
        r.v = make_float4(v[i], v[n + i], v[2 * n + i], 0.f);
        pv[i] = r;
    }

    // Morton-ordered SoA rows: x2 = x, y = X = x + dt v.
    __global__ void k_permute(const PV *__restrict__ pv, const unsigned *__restrict__ perm,
                              float *x2, float *y, float *X, int n, float dt)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n) return;
        PV r = pv[perm[k]];
        float px[3] = {r.p.x, r.p.y, r.p.z}, pvv[3] = {r.v.x, r.v.y, r.v.z};
        float yy[3];
        for (int c = 0; c < 3; ++c)
        {
            size_t o = (size_t)c * n + k;
            x2[o] = px[c];
            yy[c] = px[c] + dt * pvv[c];
            y[o] = yy[c];
        }
        for (int c = 0; c < 3; ++c) X[(size_t)c * n + k] = yy[c];
    }

    // Renumbered springs: key = min endpoint, val = (max endpoint, rest_len bits).
    __global__ void k_remap(const int *__restrict__ sa, const int *__restrict__ sb,
                            const float *__restrict__ rl, const int *__restrict__ where,
                            unsigned *key, unsigned long long *val, int s_n)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= s_n) return;
        int i = where[sa[s]], j = where[sb[s]];
        key[s] = (unsigned)min(i, j);
        val[s] = ((unsigned long long)(unsigned)max(i, j) << 32) |
                 (unsigned long long)__float_as_uint(rl[s]);
    }

    // Add (fx, fy, fz) to near endpoint i: lanes of a warp holding the same i
    // (consecutive, as the springs are sorted by i) are summed first and their
    // leader deposits once. i < 0 marks an empty lane.
    template <int W>
    __device__ __forceinline__ void warp_scatter(float fx, float fy, float fz,
                                                 int i, int lane, float *sh,
                                                 float *out, int n, int lo)
    {
        unsigned mask = __match_any_sync(0xffffffffu, (unsigned)i);
        int leader = __ffs(mask) - 1;
        int width = __popc(mask);
        for (int off = 1; off < 32; off <<= 1)
        {
            float tx = __shfl_down_sync(0xffffffffu, fx, off);
            float ty = __shfl_down_sync(0xffffffffu, fy, off);
            float tz = __shfl_down_sync(0xffffffffu, fz, off);
            if (off < width && lane - leader + off < width) { fx += tx; fy += ty; fz += tz; }
        }
        if (i >= 0 && lane == leader)
        {
            unsigned il = (unsigned)(i - lo);
            if (il < (unsigned)W)
            {
                atomicAdd(&sh[il], fx);
                atomicAdd(&sh[W + il], fy);
                atomicAdd(&sh[2 * W + il], fz);
            }
            else
            {
                atomicAdd(&out[i], fx);
                atomicAdd(&out[n + i], fy);
                atomicAdd(&out[2 * n + i], fz);
            }
        }
    }

    // Add (fx, fy, fz) to far endpoint j.
    template <int W>
    __device__ __forceinline__ void scatter_far(float fx, float fy, float fz,
                                                int j, float *sh, float *out, int n, int lo)
    {
        unsigned jl = (unsigned)(j - lo);
        if (jl < (unsigned)W)
        {
            atomicAdd(&sh[jl], fx);
            atomicAdd(&sh[W + jl], fy);
            atomicAdd(&sh[2 * W + jl], fz);
        }
        else
        {
            atomicAdd(&out[j], fx);
            atomicAdd(&out[n + j], fy);
            atomicAdd(&out[2 * n + j], fz);
        }
    }

    // Flush the block's shared window into out.
    template <int NT, int W>
    __device__ __forceinline__ void sh_flush(float *sh, float *out, int n, int lo)
    {
        __syncthreads();
        for (int k = threadIdx.x; k < 3 * W; k += NT)
        {
            float v = sh[k];
            if (v == 0.f) continue;
            int c = k / W, p = lo + (k - c * W);
            if (p < n) atomicAdd(&out[(size_t)c * n + p], v);
        }
    }

    struct F3 { float x, y, z; };
    __device__ __forceinline__ F3 ld3(const float *__restrict__ X, int i, int n)
    { F3 r; r.x = X[i]; r.y = X[n + i]; r.z = X[2 * n + i]; return r; }

    // Inertia part of g: (X - y) / dt^2.
    __global__ void k_init_g(const float *__restrict__ X, const float *__restrict__ y,
                             float *g, size_t n, float inv_dt2)
    {
        size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        if (i < n) g[i] = (X[i] - y[i]) * inv_dt2;
    }

    // g -= acc(X): each spring's force, - on i, + on j (i is a_s or b_s,
    // whichever is smaller; the sign of f_s flips with d).
    template <int NT, int SPT, int W>
    __global__ __launch_bounds__(NT) void k_residual(const float *__restrict__ X,
                               const unsigned *__restrict__ key,
                               const unsigned long long *__restrict__ val,
                               float *g, int s_n, int n, float stiff)
    {
        __shared__ float sh[3 * W];
        __shared__ int s_lo;
        const int tid = threadIdx.x, lane = tid & 31;
        for (int k = tid; k < 3 * W; k += NT) sh[k] = 0.f;
        const int s0 = blockIdx.x * (NT * SPT);
        if (tid == 0) s_lo = (int)key[min(s0, s_n - 1)];
        __syncthreads();
        const int lo = s_lo;
#pragma unroll
        for (int t = 0; t < SPT; ++t)
        {
            int s = s0 + t * NT + tid;
            int i = -1;
            float fx = 0.f, fy = 0.f, fz = 0.f;
            if (s < s_n)
            {
                i = (int)key[s];
                unsigned long long V = val[s];
                int j = (int)(unsigned)(V >> 32);
                float rest = __uint_as_float((unsigned)V);
                F3 a = ld3(X, i, n), b = ld3(X, j, n);
                float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
                float r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > 0.f)
                {
                    float inv = rsqrtf(r2), r = r2 * inv;
                    float m = -stiff * (r - rest) * inv;
                    fx = m * dx; fy = m * dy; fz = m * dz;
                    scatter_far<W>(fx, fy, fz, j, sh, g, n, lo);
                }
                // r == 0: no force; i stays set (adding zero) so the lanes of
                // one i stay consecutive for warp_scatter
            }
            warp_scatter<W>(-fx, -fy, -fz, i, lane, sh, g, n, lo);
        }
        sh_flush<NT, W>(sh, g, n, lo);
    }

    // A spring's clamped stiffness at X: K q = A q + (a . q) a with
    // A = stiff max(0, 1 - rest / r) and a = u sqrt(stiff - A).
    __device__ __forceinline__ bool spring_jac(F3 a, F3 b,
                                               float rest, float stiff,
                                               float &ax, float &ay, float &az, float &A)
    {
        float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
        float r2 = dx * dx + dy * dy + dz * dz;
        if (r2 <= 0.f) { ax = ay = az = A = 0.f; return false; }
        float inv = rsqrtf(r2), r = r2 * inv;
        A = stiff * fmaxf(0.f, 1.f - rest / r);
        float sb = sqrtf(stiff - A);
        ax = dx * inv * sb; ay = dy * inv * sb; az = dz * inv * sb;
        return true;
    }

    // out += elastic part of J w (out arrives holding w / dt^2).
    template <int NT, int SPT, int W>
    __global__ __launch_bounds__(NT) void k_matvec(const float *__restrict__ w,
                             const float *__restrict__ X,
                             const unsigned *__restrict__ key,
                             const unsigned long long *__restrict__ val,
                             float *out, int s_n, int n, float stiff,
                             const int *__restrict__ done)
    {
        if (*done) return;
        __shared__ float sh[3 * W];
        __shared__ int s_lo;
        const int tid = threadIdx.x, lane = tid & 31;
        for (int k = tid; k < 3 * W; k += NT) sh[k] = 0.f;
        const int s0 = blockIdx.x * (NT * SPT);
        if (tid == 0) s_lo = (int)key[min(s0, s_n - 1)];
        __syncthreads();
        const int lo = s_lo;

        int ii[SPT], jj[SPT];
        float rest[SPT];
#pragma unroll
        for (int t = 0; t < SPT; ++t)
        {
            int s = s0 + t * NT + tid;
            if (s < s_n)
            {
                ii[t] = (int)key[s];
                unsigned long long V = val[s];
                jj[t] = (int)(unsigned)(V >> 32);
                rest[t] = __uint_as_float((unsigned)V);
            }
            else { ii[t] = -1; jj[t] = 0; rest[t] = 0.f; }
        }
        float kx[SPT], ky[SPT], kz[SPT];
#pragma unroll
        for (int t = 0; t < SPT; ++t)
        {
            kx[t] = ky[t] = kz[t] = 0.f;
            if (ii[t] < 0) continue;
            int i = ii[t], j = jj[t];
            float ax, ay, az, A;
            if (!spring_jac(ld3(X, i, n), ld3(X, j, n), rest[t], stiff, ax, ay, az, A))
                continue;  // r == 0: no contribution; ii[t] stays set (see k_residual)
            float dwx = w[i] - w[j], dwy = w[n + i] - w[n + j], dwz = w[2 * n + i] - w[2 * n + j];
            float ud = ax * dwx + ay * dwy + az * dwz;
            kx[t] = A * dwx + ud * ax; ky[t] = A * dwy + ud * ay; kz[t] = A * dwz + ud * az;
            scatter_far<W>(-kx[t], -ky[t], -kz[t], j, sh, out, n, lo);
        }
#pragma unroll
        for (int t = 0; t < SPT; ++t)
            warp_scatter<W>(kx[t], ky[t], kz[t], ii[t], lane, sh, out, n, lo);
        sh_flush<NT, W>(sh, out, n, lo);
    }

    // Per-block partial sums of a . b.
    template <int T>
    __global__ void k_dot(const float *__restrict__ a, const float *__restrict__ b,
                          float *part, size_t n, const int *__restrict__ done = nullptr)
    {
        if (done && *done) return;
        typedef cub::BlockReduce<float, T> BR;
        __shared__ typename BR::TempStorage ts;
        float acc = 0.f;
        for (size_t i = blockIdx.x * (size_t)T + threadIdx.x; i < n; i += (size_t)gridDim.x * T)
            acc += a[i] * b[i];
        float s = BR(ts).Sum(acc);
        if (threadIdx.x == 0) part[blockIdx.x] = s;
    }

    template <int T>
    __global__ void k_sum(const float *__restrict__ part, float *out, int n)
    {
        typedef cub::BlockReduce<float, T> BR;
        __shared__ typename BR::TempStorage ts;
        float a = 0.f;
        for (int i = threadIdx.x; i < n; i += T) a += part[i];
        float s = BR(ts).Sum(a);
        if (threadIdx.x == 0) *out = s;
    }
    // CG: alpha = r.r / p.Jp
    template <int T>
    __global__ void k_sum_alpha(const float *__restrict__ part, const float *rz,
                                float *al, int n, const int *__restrict__ done)
    {
        if (*done) return;
        typedef cub::BlockReduce<float, T> BR;
        __shared__ typename BR::TempStorage ts;
        float a = 0.f;
        for (int i = threadIdx.x; i < n; i += T) a += part[i];
        float s = BR(ts).Sum(a);
        if (threadIdx.x == 0) *al = *rz / s;
    }

    // CG: new r.r, beta, and done once r.r <= thresh.
    template <int T>
    __global__ void k_sum_beta(const float *__restrict__ part,
                               float *rr, float *be, int n,
                               const float *__restrict__ thresh, int *done)
    {
        if (*done) return;
        typedef cub::BlockReduce<float, T> BR;
        __shared__ typename BR::TempStorage ts;
        float a = 0.f;
        for (int i = threadIdx.x; i < n; i += T) a += part[i];
        float s = BR(ts).Sum(a);
        if (threadIdx.x == 0)
        {
            *be = s / *rr; *rr = s;
            if (!(s > *thresh)) *done = 1;
        }
    }

    // CG start: r.r and the stopping threshold INNER^2 |r0|^2.
    __global__ void k_set_thresh(const float *__restrict__ part, float *rr,
                                 float *thresh, float rel2, int *done, int npart)
    {
        float s = 0.f;
        for (int i = 0; i < npart; ++i) s += part[i];
        *rr = s; *thresh = rel2 * s; *done = 0;
    }

    // CG: delta += alpha p, r -= alpha Jp, partials of r.r.
    template <int T>
    __global__ void k_step_dots(float *dlt, float *r, const float *__restrict__ p,
                                const float *__restrict__ Hp,
                                const float *al, float *p_rr, size_t n,
                                const int *__restrict__ done)
    {
        if (*done) return;
        typedef cub::BlockReduce<float, T> BR;
        __shared__ typename BR::TempStorage ts;
        const float a = *al;
        float arr = 0.f;
        for (size_t i = blockIdx.x * (size_t)T + threadIdx.x; i < n; i += (size_t)gridDim.x * T)
        {
            dlt[i] += a * p[i];
            float rv = r[i] - a * Hp[i];
            r[i] = rv;
            arr += rv * rv;
        }
        float s = BR(ts).Sum(arr);
        if (threadIdx.x == 0) p_rr[blockIdx.x] = s;
    }

    // CG: p = r + beta p; Hp = p / dt^2 (k_matvec adds the springs).
    __global__ void k_p_update(float *p, const float *__restrict__ r, const float *be,
                               float *Hp, float inv_dt2, size_t n,
                               const int *__restrict__ done)
    {
        if (*done) return;
        size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        if (i >= n) return;
        float v = r[i] + (*be) * p[i];
        p[i] = v; Hp[i] = v * inv_dt2;
    }
    // CG start: r = p = -g, delta = 0, Hp = p / dt^2.
    __global__ void k_rhs(const float *__restrict__ g, float *r, float *dlt,
                          float *p, float *Hp, float inv_dt2, size_t n)
    {
        size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        if (i >= n) return;
        float v = -g[i];
        r[i] = v; dlt[i] = 0.f; p[i] = v; Hp[i] = v * inv_dt2;
    }
    __global__ void k_add(float *X, const float *__restrict__ d, size_t n)
    {
        size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
        if (i < n) X[i] += d[i];
    }

    // X and V = (X - x) / dt back in input particle order, as PV records.
    __global__ void k_finish(const float *__restrict__ X, const float *__restrict__ x2,
                             const unsigned *__restrict__ perm, PV *out, int n, float dt)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= n) return;
        float ox[3], ov[3];
        for (int c = 0; c < 3; ++c)
        { size_t o = (size_t)c * n + k; ox[c] = X[o]; ov[c] = (ox[c] - x2[o]) / dt; }
        PV r;
        r.p = make_float4(ox[0], ox[1], ox[2], 0.f);
        r.v = make_float4(ov[0], ov[1], ov[2], 0.f);
        out[perm[k]] = r;
    }
    // PV records into the SoA outputs.
    __global__ void k_split(const PV *__restrict__ out, float *ox, float *ov, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        PV r = out[i];
        ox[i] = r.p.x; ox[n + i] = r.p.y; ox[2 * n + i] = r.p.z;
        ov[i] = r.v.x; ov[n + i] = r.v.y; ov[2 * n + i] = r.v.z;
    }

    class MassSpringNewtonianImplicit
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
                   float tol)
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
            tol_ = tol;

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

        ~MassSpringNewtonianImplicit()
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
        float stiff_ = 0.0f, dt_ = 0.0f, tol_ = 0.0f;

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
            key_bits_ = (n_ > 1) ? (32 - __builtin_clz((unsigned)(n_ - 1))) : 1;

            const size_t np = (size_t)n_, ns = (size_t)s_, v3 = 3 * np * sizeof(float);
            float **vecs[] = {&d_x2_, &d_y_, &d_g_, &d_dlt_, &d_r_, &d_p_, &d_Hp_};
            for (float **q : vecs) ck(cudaMalloc(q, v3), "malloc vector");
            ck(cudaMalloc(&d_X_, v3), "malloc X");
            ck(cudaMalloc(&d_where_, np * sizeof(int)), "malloc where");
            ck(cudaMalloc(&d_pk_, np * sizeof(unsigned)), "malloc pkey");
            ck(cudaMalloc(&d_pk2_, np * sizeof(unsigned)), "malloc pkey2");
            ck(cudaMalloc(&d_pi_, np * sizeof(unsigned)), "malloc pidx");
            ck(cudaMalloc(&d_perm_, np * sizeof(unsigned)), "malloc perm");
            ck(cudaMalloc(&d_sk_, ns * sizeof(unsigned)), "malloc skey");
            ck(cudaMalloc(&d_sk2_, ns * sizeof(unsigned)), "malloc skey2");
            ck(cudaMalloc(&d_sv_, ns * sizeof(unsigned long long)), "malloc sval");
            ck(cudaMalloc(&d_sv2_, ns * sizeof(unsigned long long)), "malloc sval2");
            ck(cudaMalloc(&d_pv_, np * sizeof(PV)), "malloc pv");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(unsigned)), "malloc bbox");
            ck(cudaMalloc(&d_part1_, NPART * sizeof(float)), "malloc part1");
            ck(cudaMalloc(&d_sc_, 6 * sizeof(float)), "malloc scalars");
            ck(cudaMallocHost(&h_sc_, 2 * sizeof(float)), "malloc pinned");
            ck(cudaMalloc(&d_done_, sizeof(int)), "malloc done");
            ck(cudaMallocHost(&h_done_, sizeof(int)), "malloc pinned done");

            // size queries only: with a null buffer cub launches nothing
            size_t tp = 0, ts = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, tp, d_pk_, d_pk2_, d_pi_, d_perm_, n_, 0, 30);
            cub::DeviceRadixSort::SortPairs(nullptr, ts, d_sk_, d_sk2_, d_sv_, d_sv2_, s_, 0, key_bits_);
            tmp_bytes_ = tp > ts ? tp : ts;
            ck(cudaMalloc(&d_tmp_, tmp_bytes_), "malloc cub tmp");
        }

        void compute()
        {
            const int *d_sa = d_spring_, *d_sb = d_spring_ + s_;
            const int nbn = (n_ + TB - 1) / TB;
            const int nbs = (s_ + TB - 1) / TB;
            const int nbv = (int)((3ull * n_ + TB - 1) / TB);
            const int nbf = (s_ + SNT * SPT - 1) / (SNT * SPT);
            const size_t nv = 3ull * n_;
            const float inv_dt2 = 1.f / (dt_ * dt_);

            k_bbox_init<<<1, 32>>>(d_bb_, d_bb_ + 3);
            k_bbox<<<nbn, TB>>>(d_par_x_, n_, d_bb_, d_bb_ + 3);
            k_morton<<<nbn, TB>>>(d_par_x_, n_, d_bb_, d_bb_ + 3, d_pk_, d_pi_);
            cub::DeviceRadixSort::SortPairs(d_tmp_, tmp_bytes_, d_pk_, d_pk2_,
                                            d_pi_, d_perm_, n_, 0, 30);
            k_invert<<<nbn, TB>>>(d_perm_, d_where_, n_);
            k_pack<<<nbn, TB>>>(d_par_x_, d_par_v_, d_pv_, n_);
            k_permute<<<nbn, TB>>>(d_pv_, d_perm_, d_x2_, d_y_, d_X_, n_, dt_);
            k_remap<<<nbs, TB>>>(d_sa, d_sb, d_rest_len_, d_where_, d_sk_, d_sv_, s_);
            cub::DeviceRadixSort::SortPairs(d_tmp_, tmp_bytes_, d_sk_, d_sk2_,
                                            d_sv_, d_sv2_, s_, 0, key_bits_);

            float *d_gg = d_sc_, *d_rr = d_sc_ + 1, *d_th = d_sc_ + 2,
                  *d_al = d_sc_ + 3, *d_be = d_sc_ + 4;
            float g0 = 0.f;

            for (int nit = 0; nit < MAX_NEWTON; ++nit)
            {
                k_init_g<<<nbv, TB>>>(d_X_, d_y_, d_g_, nv, inv_dt2);
                k_residual<SNT, SPT, SW><<<nbf, SNT>>>(d_X_, d_sk2_, d_sv2_, d_g_,
                                                       s_, n_, stiff_);
                k_dot<RTB><<<NPART, RTB>>>(d_g_, d_g_, d_part1_, nv);
                k_sum<RTB><<<1, RTB>>>(d_part1_, d_gg, NPART);
                ck(cudaMemcpy(h_sc_, d_gg, sizeof(float), cudaMemcpyDeviceToHost), "D2H |g|");
                float gn = sqrtf(h_sc_[0]);
                if (nit == 0) g0 = gn;
                if (!(gn > tol_ * g0)) break;

                k_rhs<<<nbv, TB>>>(d_g_, d_r_, d_dlt_, d_p_, d_Hp_, inv_dt2, nv);
                k_dot<RTB><<<NPART, RTB>>>(d_r_, d_r_, d_part1_, nv);
                k_set_thresh<<<1, 1>>>(d_part1_, d_rr, d_th, INNER * INNER, d_done_, NPART);

                for (int cg = 0; cg < MAX_CG; )
                {
                    for (int b = 0; b < CG_BATCH && cg < MAX_CG; ++b, ++cg)
                    {
                        k_matvec<SNT, SPT, SW><<<nbf, SNT>>>(d_p_, d_X_, d_sk2_, d_sv2_,
                                                             d_Hp_, s_, n_, stiff_, d_done_);
                        k_dot<RTB><<<NPART, RTB>>>(d_p_, d_Hp_, d_part1_, nv, d_done_);
                        k_sum_alpha<RTB><<<1, RTB>>>(d_part1_, d_rr, d_al, NPART, d_done_);
                        k_step_dots<RTB><<<NPART, RTB>>>(d_dlt_, d_r_, d_p_, d_Hp_,
                                                         d_al, d_part1_, nv, d_done_);
                        k_sum_beta<RTB><<<1, RTB>>>(d_part1_, d_rr, d_be, NPART,
                                                    d_th, d_done_);
                        k_p_update<<<nbv, TB>>>(d_p_, d_r_, d_be, d_Hp_, inv_dt2, nv, d_done_);
                    }
                    ck(cudaMemcpy(h_done_, d_done_, sizeof(int), cudaMemcpyDeviceToHost),
                       "D2H cg done");
                    if (*h_done_) break;
                }
                k_add<<<nbv, TB>>>(d_X_, d_dlt_, nv);
            }

            k_finish<<<nbn, TB>>>(d_X_, d_x2_, d_perm_, d_pv_, n_, dt_);
            k_split<<<nbn, TB>>>(d_pv_, d_o_x_, d_o_v_, n_);
        }

        void release()
        {
            void *ps[] = {d_x2_, d_y_, d_g_, d_dlt_, d_r_, d_p_, d_Hp_,
                          d_where_, d_pk_, d_pk2_, d_pi_, d_perm_, d_sk_,
                          d_sk2_, d_sv_, d_sv2_, d_pv_, d_bb_, d_part1_,
                          d_sc_, d_tmp_, d_X_, d_done_};
            for (void *p : ps) if (p) cudaFree(p);
            if (h_sc_) cudaFreeHost(h_sc_);
            if (h_done_) cudaFreeHost(h_done_);
        }

        static constexpr float INNER = 2e-2f;               // relative CG tolerance on |r|
        static constexpr int NPART = 1024, RTB = 256;       // reduction blocks, threads
        static constexpr int SNT = 512, SPT = 2, SW = 256;  // spring kernels: threads,
                                                            // springs per thread, window
        static constexpr int MAX_NEWTON = 40, MAX_CG = 2000;
        static constexpr int CG_BATCH = 4;                  // CG iterations per host check

        int n_ = 0, s_ = 0, key_bits_ = 1;
        float *d_x2_ = nullptr;
        float *d_y_ = nullptr, *d_g_ = nullptr, *d_dlt_ = nullptr;
        float *d_r_ = nullptr, *d_p_ = nullptr, *d_Hp_ = nullptr;
        float *d_part1_ = nullptr, *d_sc_ = nullptr, *h_sc_ = nullptr;
        int *d_done_ = nullptr, *h_done_ = nullptr;
        float *d_X_ = nullptr;
        int *d_where_ = nullptr;
        unsigned *d_pk_ = nullptr, *d_pk2_ = nullptr, *d_pi_ = nullptr, *d_perm_ = nullptr;
        unsigned *d_sk_ = nullptr, *d_sk2_ = nullptr, *d_bb_ = nullptr;
        unsigned long long *d_sv_ = nullptr, *d_sv2_ = nullptr;
        PV *d_pv_ = nullptr;
        void *d_tmp_ = nullptr;
        size_t tmp_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(mass_spring_newtonian_implicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one implicit mass-spring integration step solved "
              "by Newton's method";

    py::class_<ref_impl::MassSpringNewtonianImplicit>(m, "MassSpringNewtonianImplicit")
        .def(py::init<>())
        .def("input", &ref_impl::MassSpringNewtonianImplicit::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("spring"),
             py::arg("rest_len"), py::arg("stiff"), py::arg("dt"), py::arg("tol"),
             "Input the particle positions par_x and velocities par_v, the "
             "spring list spring and rest_len and the scalar parameters, copy "
             "the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::MassSpringNewtonianImplicit::exec,
             "Run one implicit integration step on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::MassSpringNewtonianImplicit::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
