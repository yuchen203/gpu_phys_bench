#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs one implicit integration step of a mass-spring system, solved by
    // XPBD: every spring and every contact between two parts of the cloth is a
    // compliant constraint carrying a Lagrange multiplier, and each iteration
    // computes every multiplier increment from the same positions, then moves
    // each particle by the average of the corrections its constraints
    // proposed. The constraint, the compliance, the multiplier update, the
    // averaging and the iteration count are specified in the task
    // description; this block only pins the array formats. Nothing
    // constrains how the corrections are gathered onto the particles, how the
    // per-particle constraint counts (springs plus contacts) are obtained, or
    // how the system is stored internally.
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
    // spring. The scalars are the stiffness stiff, whose reciprocal is the
    // compliance both constraint kinds carry (divided by dt^2 in the solve);
    // the cloth thickness, which is the separation a contact enforces and the
    // radius within which a pair of particles counts as a contact; the
    // timestep dt; the iteration count num_iters; and the under-relaxation
    // factor relax.
    // The iteration count is part of the answer, not a convergence budget.
    //
    // The contacts are not an input. They are defined by the positions and the
    // thickness, they are found once before the first iteration and then held
    // fixed, and finding them is part of what is timed. Their number is a
    // property of the input: reserve a bound in allocate() that holds for any
    // input, or size their storage in compute() from what the search finds.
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

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_particles_, num_springs_ and the scalar parameters. Allocation
        // only: no kernel launches, copies, memsets or other GPU work, no
        // device, stream or kernel configuration, no creation of streams,
        // events, CUDA graphs or library handles, and nothing that reads the
        // input data. Size queries that launch nothing and read-only property
        // queries are fine. Storage sized by the input data belongs in
        // compute() (timed), or reserve a bound here.
        void allocate() {}

        // compute(): the whole step, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(xpbd_gen, m)
{
    m.doc() = "pybind11 + CUDA: one implicit mass-spring integration step solved "
              "by XPBD";

    py::class_<gen_impl::Xpbd>(m, "Xpbd")
        .def(py::init<>())
        .def("input", &gen_impl::Xpbd::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("spring"),
             py::arg("rest_len"), py::arg("stiff"), py::arg("thickness"),
             py::arg("dt"), py::arg("num_iters"), py::arg("relax"),
             "Input the particle positions par_x and velocities par_v, the "
             "spring endpoints spring and rest lengths rest_len, and the "
             "scalar parameters, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &gen_impl::Xpbd::exec,
             "Run one XPBD step on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::Xpbd::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
