#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs the self-collision solve of an XPBD cloth simulator: every pair of
    // particles closer together than the cloth's thickness is a contact
    // carrying a Lagrange multiplier, and each iteration computes every
    // multiplier increment from the same positions, then moves each particle by
    // the average of the corrections its contacts proposed. A contact may push
    // but never pull. Nothing here integrates: the prediction that produced
    // these positions has already happened, no velocity is read or written, and
    // the positions given are the positions the solve starts from.
    //
    // The contacts are not an input. They are defined by the positions and the
    // thickness, they are found once before the first iteration and then held
    // fixed, and finding them is part of what is timed. The constraint, the
    // compliance, the multiplier update, the averaging and the iteration count
    // are specified in the task description; this block only pins the array
    // formats. Nothing constrains how the contacts are found, how the
    // corrections are gathered onto the particles, how the per-particle contact
    // counts are obtained, or how any of it is stored internally.
    //
    // --- input format ------------------------------------------------------
    // The one input array is C-contiguous:
    //
    //   par_p     float32, shape (3, num_particles): particle positions, the
    //             component as the leading axis, already predicted
    //
    // The particle count is inferred from par_p. The scalars are the cloth
    // thickness `thickness`, which is the separation the solve enforces and the
    // radius within which a pair counts as a contact; the contact stiffness
    // stiff; the timestep dt -- which enters only through the compliance
    // (1/stiff)/dt^2, since nothing here is integrated -- the iteration count
    // num_iters, and the under-relaxation factor relax. The iteration count is
    // part of the answer, not a convergence budget.
    //
    // The number of contacts is a property of the input, not a constant, and
    // is not known until the search runs: reserve a bound in allocate() that
    // holds for any input, or size the storage in compute() from what the
    // search finds.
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

PYBIND11_MODULE(self_collision_xpbd_gen, m)
{
    m.doc() = "pybind11 + CUDA: XPBD cloth self-collision solve";

    py::class_<gen_impl::SelfCollisionXpbd>(m, "SelfCollisionXpbd")
        .def(py::init<>())
        .def("input", &gen_impl::SelfCollisionXpbd::input,
             py::arg("par_p"), py::arg("thickness"), py::arg("stiff"),
             py::arg("dt"), py::arg("num_iters"), py::arg("relax"),
             "Input the predicted particle positions par_p and the scalar "
             "parameters, copy the array to the device, keep the scalars, and "
             "allocate.")
        .def("exec", &gen_impl::SelfCollisionXpbd::exec,
             "Run the XPBD self-collision solve on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::SelfCollisionXpbd::output,
             py::arg("o_p"),
             "Output the solved positions back into a numpy array.");
}
