#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Evaluates the surface tension force of a phase-field two-phase solver on
    // a periodic grid: the chemical potential of the double-well free energy
    // and the isotropic D3Q19 Laplacian of the order parameter, the isotropic
    // D3Q19 gradient of the same field, and their product. The lattice, the
    // free energy and the two stencils are specified in the task description;
    // this block only pins the array formats. Nothing constrains how the grid
    // is stored internally, or how the two stencils -- which read one and the
    // same neighbourhood -- are organised between them.
    //
    // --- input format ------------------------------------------------------
    // par_phi is 3D of shape (res_x, res_y, res_z), float32 and C-contiguous,
    // so z is the fastest-varying axis:
    //
    //   par_phi[x, y, z]  the order parameter of the cell at grid coordinates
    //                     (x, y, z): 0 in one fluid, 1 in the other, varying
    //                     smoothly across the interface between them
    //
    // The grid resolution is inferred from that shape, and the three axes need
    // not be equal. The scalars are the free-energy coefficients beta and
    // kappa. Everything is in lattice units.
    //
    // --- the step ----------------------------------------------------------
    // At each cell, with every neighbour index wrapping periodically:
    //
    //   lap = 6 * sum_i w_i ( phi(x + c_i) - phi(x) )
    //   g   = 3 * sum_i w_i c_i ( phi(x + c_i) - phi(x) )
    //   mu  = 4 * beta * phi * (phi - 1) * (phi - 0.5)  -  kappa * lap
    //   F   = mu * g
    //
    // The two stencils read the same nineteen cells: a scalar Laplacian and a
    // vector gradient are different reductions of one neighbourhood.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (3, res_x, res_y, res_z) holding the surface
    // tension force, component c at [c, x, y, z] for c = 0, 1, 2 along x, y, z.
    // Where all nineteen cells the stencils read hold exactly the same value,
    // the gradient is exactly zero and so is the force, whatever that value
    // is. Nothing is written to disk: the caller supplies the
    // destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class SurfaceTensionPhaseField
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_phi,
                   float beta, float kappa)
        {
            auto b = par_phi.request();
            if (b.ndim != 3)
                throw std::runtime_error("par_phi must have shape (res_x, res_y, res_z)");
            if (b.shape[0] < 1 || b.shape[1] < 1 || b.shape[2] < 1)
                throw std::runtime_error("par_phi must be non-empty");
            res_x_ = static_cast<int>(b.shape[0]);
            res_y_ = static_cast<int>(b.shape[1]);
            res_z_ = static_cast<int>(b.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            beta_ = beta;
            kappa_ = kappa;

            ck(cudaMalloc(&d_par_phi_, sizeof(float) * num_cells_), "cudaMalloc par_phi");
            ck(cudaMalloc(&d_o_f_, sizeof(float) * 3 * num_cells_), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_phi_, b.ptr, sizeof(float) * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_phi");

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
        // array of shape (3, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto b = o_f.request();
            if (b.ndim != 4 || b.shape[0] != 3 || b.shape[1] != res_x_ ||
                b.shape[2] != res_y_ || b.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (3, res_x, res_y, res_z)");
            ck(cudaMemcpy(b.ptr, d_o_f_, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~SurfaceTensionPhaseField()
        {
            release();
            cudaFree(d_par_phi_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float beta_ = 0.0f, kappa_ = 0.0f;

        // Input device buffer, laid out exactly as par_phi: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_phi_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (3, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // res_x_, res_y_, res_z_ and the scalar parameters. Allocation only:
        // no kernel launches, copies, memsets or other GPU work, no device,
        // stream or kernel configuration, no creation of streams, events, CUDA
        // graphs or library handles, and nothing that reads the input data.
        // Size queries that launch nothing and read-only property queries are
        // fine. Storage sized by the input data belongs in compute() (timed),
        // or reserve a bound here.
        void allocate() {}

        // compute(): the whole step, run between exec()'s CUDA events. Read
        // the input device buffer, write the output device buffer. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(surface_tension_phase_field_gen, m)
{
    m.doc() = "pybind11 + CUDA: the surface tension force of a phase-field two-phase solver";

    py::class_<gen_impl::SurfaceTensionPhaseField>(m, "SurfaceTensionPhaseField")
        .def(py::init<>())
        .def("input", &gen_impl::SurfaceTensionPhaseField::input,
             py::arg("par_phi"), py::arg("beta"), py::arg("kappa"),
             "Input the phase field par_phi and the free-energy coefficients "
             "beta and kappa, copy the array to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &gen_impl::SurfaceTensionPhaseField::exec,
             "Evaluate the surface tension force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::SurfaceTensionPhaseField::output,
             py::arg("o_f"),
             "Output the surface tension force back into a numpy array of "
             "shape (3, res_x, res_y, res_z).");
}
