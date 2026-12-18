#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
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

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_particles_ and the scalar parameters. Allocation only: no kernel
        // launches, copies, memsets or other GPU work, no device, stream or
        // kernel configuration, no creation of streams, events, CUDA graphs or
        // library handles, and nothing that reads the input data. Size queries
        // that launch nothing and read-only property queries are fine. Storage
        // sized by the input data belongs in compute() (timed), or reserve a
        // bound here.
        void allocate() {}

        // compute(): the whole solve, run between exec()'s CUDA events. Read
        // the input device buffer, write the output device buffer. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(solve_constraint_pbf_gen, m)
{
    m.doc() = "pybind11 + CUDA: Position-Based Fluids constraint solve";

    py::class_<gen_impl::SolveConstraintPbf>(m, "SolveConstraintPbf")
        .def(py::init<>())
        .def("input", &gen_impl::SolveConstraintPbf::input,
             py::arg("par_p"), py::arg("h"), py::arg("rho0"), py::arg("eps"),
             py::arg("corr_k"), py::arg("corr_dq"), py::arg("corr_n"),
             py::arg("dom_len"), py::arg("num_iters"),
             "Input the particle positions par_p and the scalar parameters, "
             "copy the array to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::SolveConstraintPbf::exec,
             "Run the constraint solve on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::SolveConstraintPbf::output,
             py::arg("o_p"),
             "Output the solved particle positions back into a numpy array.");
}
