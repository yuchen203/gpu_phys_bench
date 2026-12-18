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

    // Runs the constraint solve of a Position-Based Fluids simulator: each
    // iteration computes a density-constraint multiplier for every particle
    // and then moves the particles by the correction those multipliers
    // imply. The kernels, the constraint, the multiplier, the correction and
    // the boundary clamp are specified in the task description; this block
    // only pins the array formats. Nothing constrains how neighbours are
    // found or how the particles are stored internally.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32 and C-contiguous, so a row runs contiguously over
    // particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //
    // The particle count is inferred from that shape. The scalars are the
    // kernel radius h, the rest density rho0, the relaxation term eps, the
    // artificial pressure parameters corr_k, corr_dq and the integer exponent
    // corr_n, the domain edge dom_len (the box is [0, dom_len]^3), and
    // num_iters, the number of solve iterations to run.
    //
    // --- output format -----------------------------------------------------
    // The particle positions after the solve, shape (3, num_particles), in
    // the same particle order as the input. Nothing is written to disk: the
    // caller supplies the destination array and output() fills it.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Neighbour search: a uniform grid of nc^3 cells of edge cs = dom_len / nc
    // (about h / 2) over the box. Every sweep works on the
    // particles counting-sorted by cell, so each cell's particles are the
    // contiguous range [off[c], off[c + 1]). Particle records are float4:
    // position plus the original index (as int bits) or lambda in w.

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

    // Packs the input into float4 records (w = original index) and bins them:
    // cr = (cell, rank within the cell).
    __global__ void k_pack(const float *__restrict__ sp, float4 *__restrict__ pos,
                           int2 *__restrict__ cr, int *__restrict__ cnt, const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float x = sp[i], y = sp[p.n + i], z = sp[2 * p.n + i];
        pos[i] = make_float4(x, y, z, __int_as_float(i));
        int ci = cell_index(x, y, z, p);
        cr[i] = make_int2(ci, atomicAdd(&cnt[ci], 1));
    }

    // Moves every particle to its sorted slot, off[cell] + rank.
    __global__ void k_scatter(const float4 *__restrict__ pos, const int2 *__restrict__ cr,
                              const int *__restrict__ off, float4 *__restrict__ opos, const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        int2 c = cr[i];
        opos[__ldg(&off[c.x]) + c.y] = pos[i];
    }

    // Sweep 1: poslam = (position, lambda).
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

    // Sweep 2 plus the clamp: opos = corrected position (w = original index),
    // and the binning (cr, cnt) for the next sort; with Final, the output
    // instead. CN = corr_n, or 0 for any.
    template <int CN, bool Final>
    __global__ __launch_bounds__(512, 3) void k_correct(const float4 *__restrict__ poslam,
                                                        const float4 *__restrict__ pos,
                                                        const int *__restrict__ off,
                                                        float4 *__restrict__ opos,
                                                        const Par p,
                                                        int2 *__restrict__ cr,
                                                        int *__restrict__ cnt,
                                                        float *__restrict__ out)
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
        if (Final)
        {
            // The last iteration writes the result back in input order.
            int o = __float_as_int(corrected.w);
            out[o] = corrected.x;
            out[p.n + o] = corrected.y;
            out[2 * p.n + o] = corrected.z;
        }
        else
        {
            opos[i] = corrected;
            int ci = cell_index(corrected.x, corrected.y, corrected.z, p);
            cr[i] = make_int2(ci, atomicAdd(&cnt[ci], 1));
        }
    }

    class SolveConstraintPbf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   float h,
                   float rho0,
                   float eps,
                   float corr_k,
                   float corr_dq,
                   int corr_n,
                   float dom_len,
                   int num_iters)
        {
            auto bp = par_p.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            h_ = h;
            rho0_ = rho0;
            eps_ = eps;
            corr_k_ = corr_k;
            corr_dq_ = corr_dq;
            corr_n_ = corr_n;
            dom_len_ = dom_len;
            num_iters_ = num_iters;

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

        ~SolveConstraintPbf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_o_p_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float h_ = 0.0f, rho0_ = 0.0f, eps_ = 0.0f;
        float corr_k_ = 0.0f, corr_dq_ = 0.0f;
        int corr_n_ = 0;
        float dom_len_ = 0.0f;
        int num_iters_ = 0;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Output device buffer, laid out exactly as o_p: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;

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

            ncell_ = static_cast<size_t>(nc) * nc * nc;
            const size_t n = num_particles_;
            ck(cudaMalloc(&d_pos_, sizeof(float4) * n), "malloc pos");
            ck(cudaMalloc(&d_pos2_, sizeof(float4) * n), "malloc pos2");
            ck(cudaMalloc(&d_lam_, sizeof(float4) * n), "malloc lam");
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
            const size_t cnt_bytes = sizeof(int) * (ncell_ + 1);

            ck(cudaMemsetAsync(d_cnt_, 0, cnt_bytes), "memset cnt");
            k_pack<<<nb, TB>>>(d_par_p_, d_pos2_, d_cr_, d_cnt_, p_);

            // Each iteration sorts the current positions (d_pos2_ -> d_pos_),
            // then runs sweep 1 and sweep 2, which bins the moved positions
            // for the next sort or, in the last iteration, writes the output.
            for (int it = 0; it < num_iters_; ++it)
            {
                const bool last = it == num_iters_ - 1;
                cub::DeviceScan::ExclusiveSum(d_tmp_, tmp_bytes_, d_cnt_, d_off_,
                                              static_cast<int>(ncell_ + 1));
                k_scatter<<<nb, TB>>>(d_pos2_, d_cr_, d_off_, d_pos_, p_);
                k_lambda<<<nb, TB>>>(d_pos_, d_off_, d_lam_, p_);
                if (!last)
                    ck(cudaMemsetAsync(d_cnt_, 0, cnt_bytes), "memset cnt");
                if (p_.cn == 4)
                    correct<4>(last, nb, TB);
                else
                    correct<0>(last, nb, TB);
            }
        }

        template <int CN>
        void correct(bool last, int nb, int TB)
        {
            if (last)
                k_correct<CN, true><<<nb, TB>>>(d_lam_, d_pos_, d_off_, d_pos2_, p_, d_cr_, d_cnt_, d_o_p_);
            else
                k_correct<CN, false><<<nb, TB>>>(d_lam_, d_pos_, d_off_, d_pos2_, p_, d_cr_, d_cnt_, d_o_p_);
        }

        void release()
        {
            cudaFree(d_pos_);
            cudaFree(d_pos2_);
            cudaFree(d_lam_);
            cudaFree(d_cr_);
            cudaFree(d_cnt_);
            cudaFree(d_off_);
            cudaFree(d_tmp_);
        }

        size_t ncell_ = 0, tmp_bytes_ = 0;
        Par p_{};
        float4 *d_pos_ = nullptr;  // sorted positions, w = original index
        float4 *d_pos2_ = nullptr; // corrected positions, before the next sort
        float4 *d_lam_ = nullptr;  // sorted positions, w = lambda
        int2 *d_cr_ = nullptr;     // (cell, rank in cell) per particle
        int *d_cnt_ = nullptr, *d_off_ = nullptr;
        void *d_tmp_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(solve_constraint_pbf_ref, m)
{
    m.doc() = "pybind11 + CUDA: Position-Based Fluids constraint solve";

    py::class_<ref_impl::SolveConstraintPbf>(m, "SolveConstraintPbf")
        .def(py::init<>())
        .def("input", &ref_impl::SolveConstraintPbf::input,
             py::arg("par_p"), py::arg("h"), py::arg("rho0"), py::arg("eps"),
             py::arg("corr_k"), py::arg("corr_dq"), py::arg("corr_n"),
             py::arg("dom_len"), py::arg("num_iters"),
             "Input the particle positions par_p and the scalar parameters, "
             "copy the array to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::SolveConstraintPbf::exec,
             "Run the constraint solve on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::SolveConstraintPbf::output,
             py::arg("o_p"),
             "Output the solved particle positions back into a numpy array.");
}
