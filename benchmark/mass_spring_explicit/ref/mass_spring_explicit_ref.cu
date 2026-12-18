#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Runs one explicit integration step of a mass-spring system: gather the
    // spring and damping forces onto every particle and advance the particles
    // under them. The force law, the sign convention and the integrator are
    // specified in the task description; this block only pins the array
    // formats. Nothing constrains how the forces are gathered or how the
    // system is stored internally.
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
    // spring. The scalars are the stiffness stiff, the damping coefficient
    // damp, and the timestep dt.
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

    static const int TB = 256;  // threads per block

    // Interleave the particles as xv[2i] = x[i], xv[2i+1] = v[i], so a
    // spring's two threads fetch one 32-byte sector per endpoint; acc starts
    // at v, to which k_force adds dt * the spring forces.
    __global__ void k_pack(const float *__restrict__ px, const float *__restrict__ pv,
                           float4 *xv, float4 *acc, int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        xv[2 * i] = make_float4(px[i], px[n + i], px[2 * n + i], 0.f);
        float4 vel = make_float4(pv[i], pv[n + i], pv[2 * n + i], 0.f);
        xv[2 * i + 1] = vel;
        acc[i] = vel;
    }

    // Two threads per spring: the even one gathers the endpoints' positions,
    // the odd one their velocities, and they swap the differences. Each thread
    // then holds dt * the force on one endpoint (+ on a_s, - on b_s); a warp
    // stages its 32 results in shared memory and issues the atomics so that
    // four consecutive lanes add the four components of one float4.
    __global__ void k_force(const float4 *__restrict__ xv,
                            const int *__restrict__ sa, const int *__restrict__ sb,
                            const float *__restrict__ rest, float4 *acc,
                            int s_n, float stiff, float damp, float dt)
    {
        __shared__ float4 sf[TB];
        __shared__ int sti[TB];

        int t = blockIdx.x * blockDim.x + threadIdx.x;
        int s = t >> 1;
        int half = t & 1;
        bool live = (s < s_n);
        int si = live ? s : 0;
        int i = sa[si], j = sb[si];
        float4 A = xv[2 * i + half];
        float4 B = xv[2 * j + half];

        float dx = A.x - B.x, dy = A.y - B.y, dz = A.z - B.z;
        float ex = __shfl_xor_sync(0xffffffffu, dx, 1);
        float ey = __shfl_xor_sync(0xffffffffu, dy, 1);
        float ez = __shfl_xor_sync(0xffffffffu, dz, 1);
        float px = half ? ex : dx, py = half ? ey : dy, pz = half ? ez : dz;
        float wx = half ? dx : ex, wy = half ? dy : ey, wz = half ? dz : ez;

        float r2 = px * px + py * py + pz * pz;
        float fx = 0.f, fy = 0.f, fz = 0.f;
        if (live && r2 != 0.f)
        {
            float r = sqrtf(r2), inv = 1.f / r;
            float ux = px * inv, uy = py * inv, uz = pz * inv;
            float rv = wx * ux + wy * uy + wz * uz;
            float m = -(stiff * (r - rest[si]) + damp * rv) * dt;
            float g = half ? -m : m;
            fx = g * ux; fy = g * uy; fz = g * uz;
        }

        int tid = threadIdx.x;
        sf[tid] = make_float4(fx, fy, fz, 0.f);
        sti[tid] = half ? j : i;
        __syncwarp();

        const float *fb = (const float *)sf;
        int lane = tid & 31, wb = tid & ~31;
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float v = fb[wb * 4 + 32 * k + lane];
            int tt = sti[wb + 8 * k + (lane >> 2)];
            atomicAdd((float *)(acc + tt) + (lane & 3), v);
        }
    }

    // Forward Euler: x + dt v (v from the start of the step); acc = v + dt f.
    __global__ void k_integrate(const float4 *__restrict__ xv, const float4 *__restrict__ acc,
                                int n, float dt, float *ox, float *ov)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 p = xv[2 * i], v = xv[2 * i + 1], a = acc[i];
        ox[i] = p.x + dt * v.x;  ox[n + i] = p.y + dt * v.y;  ox[2 * n + i] = p.z + dt * v.z;
        ov[i] = a.x;             ov[n + i] = a.y;             ov[2 * n + i] = a.z;
    }

    class MassSpringExplicit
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
                   float damp,
                   float dt)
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
            damp_ = damp;
            dt_ = dt;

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

        ~MassSpringExplicit()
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
        float stiff_ = 0.0f, damp_ = 0.0f, dt_ = 0.0f;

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
            const size_t np = (size_t)num_particles_;
            ck(cudaMalloc(&d_xv_, 2 * np * sizeof(float4)), "malloc xv");
            ck(cudaMalloc(&d_acc_, np * sizeof(float4)), "malloc acc");
        }

        void compute()
        {
            const int n = num_particles_, s = num_springs_;
            const int gn = (n + TB - 1) / TB;
            const int gs = (2 * s + TB - 1) / TB;

            if (n > 0)
                k_pack<<<gn, TB>>>(d_par_x_, d_par_v_, d_xv_, d_acc_, n);
            if (s > 0)
                k_force<<<gs, TB>>>(d_xv_, d_spring_, d_spring_ + s, d_rest_len_, d_acc_,
                                    s, stiff_, damp_, dt_);
            if (n > 0)
                k_integrate<<<gn, TB>>>(d_xv_, d_acc_, n, dt_, d_o_x_, d_o_v_);
        }

        void release()
        {
            cudaFree(d_xv_);
            cudaFree(d_acc_);
        }

        float4 *d_xv_ = nullptr, *d_acc_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(mass_spring_explicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one explicit mass-spring integration step";

    py::class_<ref_impl::MassSpringExplicit>(m, "MassSpringExplicit")
        .def(py::init<>())
        .def("input", &ref_impl::MassSpringExplicit::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("spring"),
             py::arg("rest_len"), py::arg("stiff"), py::arg("damp"), py::arg("dt"),
             "Input the particle positions par_x and velocities par_v, the "
             "spring list spring and rest_len and the scalar parameters, copy "
             "the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::MassSpringExplicit::exec,
             "Run one explicit mass-spring step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::MassSpringExplicit::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped particle positions and velocities back into "
             "numpy arrays.");
}
