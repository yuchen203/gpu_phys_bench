#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs the constraint solve of an XPBD mass-spring simulator: every spring
    // is a compliant constraint carrying a Lagrange multiplier, and each
    // iteration computes every multiplier increment from the same positions,
    // then moves each particle by the average of the corrections its springs
    // proposed. Nothing here integrates: the prediction that produced these
    // positions has already happened, no velocity is read or written, and the
    // positions given are the positions the solve starts from. The constraint,
    // the compliance, the multiplier update, the averaging and the iteration
    // count are specified in the task description; this block only pins the
    // array formats. Nothing constrains how the corrections are gathered onto
    // the particles, how the per-particle spring counts are obtained, or how
    // the system is stored internally.
    //
    // --- input format ------------------------------------------------------
    // All arrays are C-contiguous:
    //
    //   par_p     float32, shape (3, num_particles): particle positions, the
    //             component as the leading axis, already predicted
    //   spring    int32,   shape (2, num_springs): row 0 is a_s, row 1 is b_s,
    //             the two particle indices of each spring
    //   rest_len  float32, shape (num_springs,): the preferred separation of
    //             each spring
    //
    // The particle count is inferred from par_p, and the spring count from
    // spring. The scalars are the stiffness stiff, the timestep dt -- which
    // enters only through the compliance (1/stiff)/dt^2, since nothing here is
    // integrated -- the iteration count num_iters, and the under-relaxation
    // factor relax. The iteration count is part of the answer, not a
    // convergence budget.
    //
    // --- output format -----------------------------------------------------
    // The particle positions after the solve, shape (3, num_particles), in the
    // same particle order as the input. Nothing is written to disk: the caller
    // supplies the destination array and output() fills it.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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

        // compute(): the whole solve, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffer. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(solve_constraint_xpbd_gen, m)
{
    m.doc() = "pybind11 + CUDA: an XPBD mass-spring constraint solve";

    py::class_<gen_impl::SolveConstraintXpbd>(m, "SolveConstraintXpbd")
        .def(py::init<>())
        .def("input", &gen_impl::SolveConstraintXpbd::input,
             py::arg("par_p"), py::arg("spring"), py::arg("rest_len"), py::arg("stiff"), py::arg("dt"),
             py::arg("num_iters"), py::arg("relax"),
             "Input the predicted particle positions par_p, the spring "
             "endpoints spring and rest lengths rest_len and the scalar "
             "parameters, copy the arrays to the device, keep the scalars, and"
             " allocate.")
        .def("exec", &gen_impl::SolveConstraintXpbd::exec,
             "Run the XPBD constraint solve on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::SolveConstraintXpbd::output,
             py::arg("o_p"),
             "Output the solved positions back into a numpy array.");
}
