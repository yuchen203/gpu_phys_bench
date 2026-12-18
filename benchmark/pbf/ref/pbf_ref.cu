#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
namespace py = pybind11;

namespace ref_impl
{

    // Runs one full simulation step of a Position-Based Fluids solver:
    // gravity and prediction, the density constraint solve, the velocity
    // update, vorticity confinement and XSPH viscosity. The kernels, the five
    // stages and their ordering are specified in the task description; this
    // block only pins the array formats. Nothing constrains how neighbours are
    // found or how the particles are stored internally.
    //
    // --- input format ------------------------------------------------------
    // par_p and par_v are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //   par_v[c, n]  shape (3, num_particles): velocity of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //
    // The particle count is inferred from those shapes. The scalars are the
    // kernel radius h, the rest density rho0, the relaxation term eps, the
    // artificial pressure parameters corr_k, corr_dq and the integer exponent
    // corr_n, the iteration count num_iters, the domain edge dom_len (the box
    // is [0, dom_len]^3), the timestep dt, the gravitational acceleration
    // gravity (acting along -y), the confinement strength vort_eps, and the
    // viscosity coefficient visc_c.
    //
    // --- output format -----------------------------------------------------
    // The particle positions and velocities after the step, each of shape
    // (3, num_particles), in the same particle order as the input. Nothing is
    // written to disk: the caller supplies the destination arrays and output()
    // fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Neighbour search: a uniform grid of nc^3 cells of edge cs = dom_len / nc
    // (about h / 2) over the box. Particles outside the box (possible before
    // the first clamp) fall into the boundary cells. Every sweep works on the
    // particles counting-sorted by cell, so each cell's particles are the
    // contiguous range [off[c], off[c + 1]). Particle records are float4:
    // position plus one per-particle scalar in w (the original index, lambda
    // or |omega|, depending on the sweep).

    struct Par
    {
        int n;         // particle count
        int nc;        // cells per axis
        float inv_cs;  // 1 / cell edge
        int reach;     // ceil(h / cs): cells to search on each side
        float h, h2;
        float w0;      // poly6 constant 315 / (64 pi h^9)
        float g0;      // spiky gradient constant -45 / (pi h^6)
        float inv_rho0;
        float eps;
        float tc;      // w0 / W(corr_dq)
        float negk;    // -corr_k
        int cn;        // corr_n
        float dom;
        float dt, inv_dt;
        float dvy;     // -dt * gravity
        float vort_s;  // dt * vort_eps
        float visc_s;  // visc_c * w0
    };

    __device__ __forceinline__ int3 cell_of(float x, float y, float z, const Par &p)
    {
        int3 c;
        c.x = min(max(int(__fmul_rn(x, p.inv_cs)), 0), p.nc - 1);
        c.y = min(max(int(__fmul_rn(y, p.inv_cs)), 0), p.nc - 1);
        c.z = min(max(int(__fmul_rn(z, p.inv_cs)), 0), p.nc - 1);
        return c;
    }

    __device__ __forceinline__ int cell_index(float x, float y, float z, const Par &p)
    {
        int3 c = cell_of(x, y, z, p);
        return (c.x * p.nc + c.y) * p.nc + c.z;
    }

    // Calls f(t, dx, dy, dz, r2) for every sorted particle t with
    // r2 = |pi - p_t|^2 < h^2 (the particle itself included), d = pi - p_t.
    template <typename F>
    __device__ __forceinline__ void for_neighbours(const float4 pi, const float4 *__restrict__ pos,
                                                   const int *__restrict__ off, const Par &p, F &&f)
    {
        int3 c = cell_of(pi.x, pi.y, pi.z, p);
        int z0 = max(c.z - p.reach, 0), z1 = min(c.z + p.reach, p.nc - 1);
        int ax0 = max(c.x - p.reach, 0), ax1 = min(c.x + p.reach, p.nc - 1);
        int by0 = max(c.y - p.reach, 0), by1 = min(c.y + p.reach, p.nc - 1);
        for (int a = ax0; a <= ax1; ++a)
            for (int b = by0; b <= by1; ++b)
            {
                int base = (a * p.nc + b) * p.nc;
                int beg = __ldg(&off[base + z0]), end = __ldg(&off[base + z1 + 1]);
#pragma unroll 2
                for (int t = beg; t < end; ++t)
                {
                    float4 pj = __ldg(&pos[t]);
                    float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < p.h2)
                        f(t, pj, dx, dy, dz, r2);
                }
            }
    }

    // (h - r)^2 / r, so that grad W(d) = g0 * spiky(r2) * d; zero at r = 0.
    __device__ __forceinline__ float spiky(float r2, const Par &p)
    {
        float ir = (r2 > 0.f) ? rsqrtf(r2) : 0.f;
        float hr = p.h - r2 * ir;
        return hr * hr * ir;
    }

    // Stage 1 and the first binning: x0 = input positions, pos = predicted
    // positions (w = original index), cr = (cell, rank within the cell).
    __global__ void k_predict(const float *__restrict__ sp, const float *__restrict__ sv,
                              float4 *__restrict__ x0, float4 *__restrict__ pos,
                              int2 *__restrict__ cr, int *__restrict__ cnt, const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float x = sp[i], y = sp[p.n + i], z = sp[2 * p.n + i];
        x0[i] = make_float4(x, y, z, 0.f);
        float px = x + p.dt * sv[i];
        float py = y + p.dt * (sv[p.n + i] + p.dvy);
        float pz = z + p.dt * sv[2 * p.n + i];
        pos[i] = make_float4(px, py, pz, __int_as_float(i));
        int ci = cell_index(px, py, pz, p);
        cr[i] = make_int2(ci, atomicAdd(&cnt[ci], 1));
    }

    // Moves every particle to its sorted slot, off[cell] + rank. With Velocity, also forms the
    // stage 3 velocity (p - x0) / dt from the original index in w.
    template <bool Velocity>
    __global__ void k_scatter(const float4 *__restrict__ pos, const int2 *__restrict__ cr,
                              const int *__restrict__ off, float4 *__restrict__ opos, const Par p,
                              const float4 *__restrict__ x0, float4 *__restrict__ vel)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        int2 c = cr[i];
        int dst = __ldg(&off[c.x]) + c.y;
        float4 q = pos[i];
        opos[dst] = q;
        if constexpr (Velocity)
        {
            float4 o = __ldg(&x0[__float_as_int(q.w)]);
            vel[dst] = make_float4((q.x - o.x) * p.inv_dt,
                                   (q.y - o.y) * p.inv_dt,
                                   (q.z - o.z) * p.inv_dt, 0.f);
        }
    }

    // Sweep A: poslam = (position, lambda).
    __global__ __launch_bounds__(512, 3) void k_lambda(const float4 *__restrict__ pos,
                                                       const int *__restrict__ off,
                                                       float4 *__restrict__ poslam,
                                                       const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = pos[i];
        float rho = 0.f, gx = 0.f, gy = 0.f, gz = 0.f, s2 = 0.f;
        for_neighbours(pi, pos, off, p, [&](int, float4, float dx, float dy, float dz, float r2)
        {
            float q = p.h2 - r2;
            rho += q * q * q;
            float gc = spiky(r2, p);
            gx += gc * dx;
            gy += gc * dy;
            gz += gc * dz;
            s2 += gc * gc * r2;
        });
        float gr = p.g0 * p.inv_rho0;
        float den = (gx * gx + gy * gy + gz * gz + s2) * gr * gr;
        float C = rho * p.w0 * p.inv_rho0 - 1.f;
        poslam[i] = make_float4(pi.x, pi.y, pi.z, -C / (den + p.eps));
    }

    // Sweep B plus the clamp: opos = corrected position (w = original index),
    // and the binning (cr, cnt) for the next sort. CN = corr_n, or 0 for any.
    template <int CN>
    __global__ __launch_bounds__(512, 3) void k_correct(const float4 *__restrict__ poslam,
                                                        const float4 *__restrict__ pos,
                                                        const int *__restrict__ off,
                                                        float4 *__restrict__ opos,
                                                        const Par p,
                                                        int2 *__restrict__ cr,
                                                        int *__restrict__ cnt)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = poslam[i];
        float ax = 0.f, ay = 0.f, az = 0.f;
        for_neighbours(pi, poslam, off, p, [&](int, float4 pj, float dx, float dy, float dz, float r2)
        {
            float q = p.h2 - r2;
            float t3 = p.tc * q * q * q; // W(r) / W(corr_dq)
            float sc = t3;
            for (int e = 1; e < (CN ? CN : p.cn); ++e)
                sc *= t3;
            float f = (pi.w + pj.w + p.negk * sc) * spiky(r2, p);
            ax += f * dx;
            ay += f * dy;
            az += f * dz;
        });
        float gr = p.g0 * p.inv_rho0;
        float4 corrected = make_float4(fminf(fmaxf(pi.x + ax * gr, 0.f), p.dom),
                                       fminf(fmaxf(pi.y + ay * gr, 0.f), p.dom),
                                       fminf(fmaxf(pi.z + az * gr, 0.f), p.dom),
                                       pos[i].w);
        opos[i] = corrected;
        int ci = cell_index(corrected.x, corrected.y, corrected.z, p);
        cr[i] = make_int2(ci, atomicAdd(&cnt[ci], 1));
    }

    // Stage 4, first sweep: posmag = (position, |omega|), omg = omega.
    __global__ __launch_bounds__(512, 3) void k_omega(const float4 *__restrict__ pos,
                                                      const float4 *__restrict__ vel,
                                                      const int *__restrict__ off,
                                                      float4 *__restrict__ posmag,
                                                      float4 *__restrict__ omg,
                                                      const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = pos[i];
        float4 vi = vel[i];
        float ox = 0.f, oy = 0.f, oz = 0.f;
        for_neighbours(pi, pos, off, p, [&](int t, float4, float dx, float dy, float dz, float r2)
        {
            if (r2 > 0.f)
            {
                float4 vj = __ldg(&vel[t]);
                float gc = spiky(r2, p);
                float ux = vi.x - vj.x, uy = vi.y - vj.y, uz = vi.z - vj.z;
                ox += gc * (uy * dz - uz * dy);
                oy += gc * (uz * dx - ux * dz);
                oz += gc * (ux * dy - uy * dx);
            }
        });
        float wx = p.g0 * ox, wy = p.g0 * oy, wz = p.g0 * oz;
        posmag[i] = make_float4(pi.x, pi.y, pi.z, sqrtf(wx * wx + wy * wy + wz * wz));
        omg[i] = make_float4(wx, wy, wz, 0.f);
    }

    // Stage 4, second sweep: eta, N and the confinement kick, in place on vel.
    __global__ __launch_bounds__(512, 3) void k_confine(const float4 *__restrict__ posmag,
                                                        const float4 *__restrict__ omg,
                                                        const int *__restrict__ off,
                                                        float4 *__restrict__ vel,
                                                        const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = posmag[i];
        float ex = 0.f, ey = 0.f, ez = 0.f;
        for_neighbours(pi, posmag, off, p, [&](int, float4 pj, float dx, float dy, float dz, float r2)
        {
            float gc = spiky(r2, p) * pj.w;
            ex += gc * dx;
            ey += gc * dy;
            ez += gc * dz;
        });
        ex *= p.g0;
        ey *= p.g0;
        ez *= p.g0;
        float el = sqrtf(ex * ex + ey * ey + ez * ez);
        float inv = el > 0.f ? 1.f / el : 0.f;
        ex *= inv;
        ey *= inv;
        ez *= inv;
        float4 w = omg[i];
        float4 v = vel[i];
        vel[i] = make_float4(v.x + p.vort_s * (ey * w.z - ez * w.y),
                             v.y + p.vort_s * (ez * w.x - ex * w.z),
                             v.z + p.vort_s * (ex * w.y - ey * w.x), 0.f);
    }

    // Stage 5: XSPH. Writes (position, velocity) of each particle, back in
    // input order, as one 32-byte record rec[2 o], rec[2 o + 1].
    __global__ __launch_bounds__(512, 3) void k_xsph(const float4 *__restrict__ pos,
                                                     const float4 *__restrict__ vel,
                                                     const int *__restrict__ off,
                                                     float4 *__restrict__ rec,
                                                     const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = pos[i];
        float4 vi = vel[i];
        float ax = 0.f, ay = 0.f, az = 0.f;
        for_neighbours(pi, pos, off, p, [&](int t, float4, float dx, float dy, float dz, float r2)
        {
            float4 vj = __ldg(&vel[t]);
            float q = p.h2 - r2;
            float w = q * q * q;
            ax += (vj.x - vi.x) * w;
            ay += (vj.y - vi.y) * w;
            az += (vj.z - vi.z) * w;
        });
        int o = __float_as_int(pi.w);
        rec[2 * o] = make_float4(pi.x, pi.y, pi.z, vi.x + p.visc_s * ax);
        rec[2 * o + 1] = make_float4(vi.y + p.visc_s * ay, vi.z + p.visc_s * az, 0.f, 0.f);
    }

    // The records back into the (3, n) output rows.
    __global__ void k_rows(const float4 *__restrict__ rec, float *__restrict__ outp,
                           float *__restrict__ outv, const Par p)
    {
        int o = blockIdx.x * blockDim.x + threadIdx.x;
        if (o >= p.n)
            return;
        float4 a = rec[2 * o], b = rec[2 * o + 1];
        outp[o] = a.x; outp[p.n + o] = a.y; outp[2 * p.n + o] = a.z;
        outv[o] = a.w; outv[p.n + o] = b.x; outv[2 * p.n + o] = b.y;
    }

    class Pbf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   float h,
                   float rho0,
                   float eps,
                   float corr_k,
                   float corr_dq,
                   int corr_n,
                   int num_iters,
                   float dom_len,
                   float dt,
                   float gravity,
                   float vort_eps,
                   float visc_c)
        {
            auto bp = par_p.request(), bv = par_v.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            h_ = h;
            rho0_ = rho0;
            eps_ = eps;
            corr_k_ = corr_k;
            corr_dq_ = corr_dq;
            corr_n_ = corr_n;
            num_iters_ = num_iters;
            dom_len_ = dom_len;
            dt_ = dt;
            gravity_ = gravity;
            vort_eps_ = vort_eps;
            visc_c_ = visc_c;

            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes), "cudaMalloc par_v");
            ck(cudaMalloc(&d_o_p_, bytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_v_, bytes), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_v");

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
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_v)
        {
            auto bp = o_p.request(), bv = o_v.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~Pbf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_o_p_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float h_ = 0.0f, rho0_ = 0.0f, eps_ = 0.0f;
        float corr_k_ = 0.0f, corr_dq_ = 0.0f;
        int corr_n_ = 0, num_iters_ = 0;
        float dom_len_ = 0.0f, dt_ = 0.0f, gravity_ = 0.0f;
        float vort_eps_ = 0.0f, visc_c_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;

        // Output device buffers, laid out exactly as o_p and o_v: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            const float PI = 3.14159265358979323846f;
            // Cells of edge about h / 2, but no more cells than a few per particle
            // (and at most 1024 per axis), so a small h cannot blow up the grid.
            const float cap = std::min(cbrtf(std::max(4.0f * num_particles_, 2097152.0f)), 1024.0f);
            int nc = static_cast<int>(std::min(2.0f * floorf(dom_len_ / h_), cap));
            nc = std::max(nc, 1);
            float cs = dom_len_ / nc;
            float w0 = 315.0f / (64.0f * PI * powf(h_, 9.0f));
            float wdq = w0 * powf(h_ * h_ - corr_dq_ * corr_dq_, 3.0f);

            p_.n = num_particles_;
            p_.nc = nc;
            p_.inv_cs = 1.0f / cs;
            p_.reach = static_cast<int>(ceilf(h_ / cs));
            p_.h = h_;
            p_.h2 = h_ * h_;
            p_.w0 = w0;
            p_.g0 = -45.0f / (PI * powf(h_, 6.0f));
            p_.inv_rho0 = 1.0f / rho0_;
            p_.eps = eps_;
            p_.tc = w0 / wdq;
            p_.negk = -corr_k_;
            p_.cn = corr_n_;
            p_.dom = dom_len_;
            p_.dt = dt_;
            p_.inv_dt = 1.0f / dt_;
            p_.dvy = -dt_ * gravity_;
            p_.vort_s = dt_ * vort_eps_;
            p_.visc_s = visc_c_ * w0;

            ncell_ = static_cast<size_t>(nc) * nc * nc;
            const size_t n = num_particles_;
            ck(cudaMalloc(&d_x0_, sizeof(float4) * 2 * n), "malloc x0"); // also the output records
            ck(cudaMalloc(&d_pos_, sizeof(float4) * n), "malloc pos");
            ck(cudaMalloc(&d_pos2_, sizeof(float4) * n), "malloc pos2");
            ck(cudaMalloc(&d_aux_, sizeof(float4) * n), "malloc aux");
            ck(cudaMalloc(&d_omg_, sizeof(float4) * n), "malloc omg");
            ck(cudaMalloc(&d_cr_, sizeof(int2) * n), "malloc cellrank");
            ck(cudaMalloc(&d_cnt_, sizeof(int) * (ncell_ + 1)), "malloc cnt");
            ck(cudaMalloc(&d_off_, sizeof(int) * (ncell_ + 1)), "malloc off");

            // a size query only: with a null buffer cub launches nothing
            tmp_bytes_ = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes_, d_cnt_, d_off_,
                                          static_cast<int>(ncell_ + 1));
            ck(cudaMalloc(&d_tmp_, tmp_bytes_), "malloc cub tmp");
        }

        void compute()
        {
            const int TB = 512;
            const int nb = (num_particles_ + TB - 1) / TB;

            // Stage 1, binned by cell for the first sort.
            ck(cudaMemsetAsync(d_cnt_, 0, sizeof(int) * (ncell_ + 1)), "memset cnt");
            k_predict<<<nb, TB>>>(d_par_p_, d_par_v_, d_x0_, d_pos2_, d_cr_, d_cnt_, p_);

            // Stage 2: each iteration sorts the current positions, then runs
            // sweep A and sweep B, which also bins the moved positions.
            for (int it = 0; it < num_iters_; ++it)
            {
                sort_into(d_pos2_, d_pos_, nb, TB);
                k_lambda<<<nb, TB>>>(d_pos_, d_off_, d_aux_, p_);
                ck(cudaMemsetAsync(d_cnt_, 0, sizeof(int) * (ncell_ + 1)), "memset cnt");
                if (p_.cn == 4)
                    k_correct<4><<<nb, TB>>>(d_aux_, d_pos_, d_off_, d_pos2_, p_, d_cr_, d_cnt_);
                else
                    k_correct<0><<<nb, TB>>>(d_aux_, d_pos_, d_off_, d_pos2_, p_, d_cr_, d_cnt_);
            }

            // Stage 3 (velocity into d_aux_) with the final sort, then stages 4 and 5.
            sort_into(d_pos2_, d_pos_, nb, TB, true);
            k_omega<<<nb, TB>>>(d_pos_, d_aux_, d_off_, d_pos2_, d_omg_, p_);
            k_confine<<<nb, TB>>>(d_pos2_, d_omg_, d_off_, d_aux_, p_);
            k_xsph<<<nb, TB>>>(d_pos_, d_aux_, d_off_, d_x0_, p_);
            k_rows<<<nb, TB>>>(d_x0_, d_o_p_, d_o_v_, p_);
        }

        void release()
        {
            cudaFree(d_x0_);
            cudaFree(d_pos_);
            cudaFree(d_pos2_);
            cudaFree(d_aux_);
            cudaFree(d_omg_);
            cudaFree(d_cr_);
            cudaFree(d_cnt_);
            cudaFree(d_off_);
            cudaFree(d_tmp_);
        }

        // Counting sort of src into dst from the binning in d_cr_ / d_cnt_.
        void sort_into(float4 *src, float4 *dst, int nb, int TB, bool velocity = false)
        {
            cub::DeviceScan::ExclusiveSum(d_tmp_, tmp_bytes_, d_cnt_, d_off_,
                                          static_cast<int>(ncell_ + 1));
            if (velocity)
                k_scatter<true><<<nb, TB>>>(src, d_cr_, d_off_, dst, p_, d_x0_, d_aux_);
            else
                k_scatter<false><<<nb, TB>>>(src, d_cr_, d_off_, dst, p_, d_x0_, d_aux_);
        }

        size_t ncell_ = 0, tmp_bytes_ = 0;
        Par p_{};
        float4 *d_x0_ = nullptr;              // input positions; at the end the output records
        float4 *d_pos_ = nullptr, *d_pos2_ = nullptr;
        float4 *d_aux_ = nullptr;             // lambdas, then the velocities
        float4 *d_omg_ = nullptr;             // vorticity
        int2 *d_cr_ = nullptr;                // (cell, rank in cell) per particle
        int *d_cnt_ = nullptr, *d_off_ = nullptr;
        void *d_tmp_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(pbf_ref, m)
{
    m.doc() = "pybind11 + CUDA: one Position-Based Fluids simulation step";

    py::class_<ref_impl::Pbf>(m, "Pbf")
        .def(py::init<>())
        .def("input", &ref_impl::Pbf::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("h"), py::arg("rho0"),
             py::arg("eps"), py::arg("corr_k"), py::arg("corr_dq"), py::arg("corr_n"),
             py::arg("num_iters"), py::arg("dom_len"), py::arg("dt"),
             py::arg("gravity"), py::arg("vort_eps"), py::arg("visc_c"),
             "Input the particle positions par_p and velocities par_v and the "
             "scalar parameters, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &ref_impl::Pbf::exec,
             "Run one PBF simulation step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::Pbf::output,
             py::arg("o_p"), py::arg("o_v"),
             "Output the stepped particle positions and velocities back into "
             "numpy arrays.");
}
