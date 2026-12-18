#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs the vorticity confinement step of a Position-Based Fluids
    // simulator: each particle's vorticity is estimated from the velocities
    // of its neighbours, the direction in which that vorticity gets stronger
    // is estimated from the neighbours' vorticity magnitudes, and the
    // resulting force updates the velocity. The kernel gradient, the two
    // sweeps and the update are specified in the task description; this block
    // only pins the array formats. Nothing constrains how neighbours are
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
    // kernel radius h, the confinement strength vort_eps and the timestep dt.
    //
    // --- output format -----------------------------------------------------
    // The particle velocities after the step, shape (3, num_particles), in
    // the same particle order as the input. The positions are unchanged and
    // are not returned. Nothing is written to disk: the caller supplies the
    // destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class VorticityConfinementPbf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   float h,
                   float vort_eps,
                   float dt)
        {
            auto bp = par_p.request(), bv = par_v.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            h_ = h;
            vort_eps_ = vort_eps;
            dt_ = dt;

            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes), "cudaMalloc par_v");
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

        // (3) output: copy the output device buffer into the provided numpy
        // array of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_v)
        {
            auto bv = o_v.request();
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~VorticityConfinementPbf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float h_ = 0.0f;
        float vort_eps_ = 0.0f;
        float dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;

        // Output device buffer, laid out exactly as o_v: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_v_ = nullptr;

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

        // compute(): the whole step, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffer. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(vorticity_confinement_pbf_gen, m)
{
    m.doc() = "pybind11 + CUDA: Position-Based Fluids vorticity confinement";

    py::class_<gen_impl::VorticityConfinementPbf>(m, "VorticityConfinementPbf")
        .def(py::init<>())
        .def("input", &gen_impl::VorticityConfinementPbf::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("h"),
             py::arg("vort_eps"), py::arg("dt"),
             "Input the particle positions par_p and velocities par_v and the "
             "scalar parameters, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &gen_impl::VorticityConfinementPbf::exec,
             "Run the vorticity confinement step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::VorticityConfinementPbf::output,
             py::arg("o_v"),
             "Output the updated particle velocities back into a numpy array.");
}
