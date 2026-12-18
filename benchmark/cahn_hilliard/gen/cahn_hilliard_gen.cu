#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs one full step of the phase-field half of a two-phase D3Q19 lattice
    // Boltzmann solver: the order parameter as the zeroth moment of the
    // distributions, the chemical potential from the double-well free energy
    // and the lattice Laplacian of that order parameter, a single-relaxation
    // collision toward an equilibrium carrying the chemical potential, and
    // streaming on a periodic grid. Together these advance the Cahn-Hilliard
    // equation for phi. The lattice, the free energy, the equilibrium and the
    // shift are specified in the task description; this block only pins the
    // array formats. Nothing constrains how the grid is stored internally, or
    // how the four stages are organised between them.
    //
    // --- input format ------------------------------------------------------
    // Both arrays are float32 and C-contiguous, so z is the fastest-varying
    // axis:
    //
    //   par_h[i, x, y, z]  shape (19, res_x, res_y, res_z): the phase-field
    //                      distribution of the cell at grid coordinates
    //                      (x, y, z) along lattice direction i, numbered as in
    //                      the task description
    //   par_u[c, x, y, z]  shape (3, res_x, res_y, res_z): component c of that
    //                      cell's velocity, c = 0, 1, 2 for x, y, z. Given, not
    //                      computed: it belongs to the flow half of the solver
    //                      and this step only reads it.
    //
    // The grid resolution is inferred from those shapes, which must agree; the
    // leading axis is always 19 and 3 respectively, and the three grid axes
    // need not be equal. The scalars are the relaxation time tau_phi, the
    // mobility, and the free-energy coefficients beta and kappa. Everything is
    // in lattice units.
    //
    // --- output format -----------------------------------------------------
    // The phase-field distributions after the full step, shape
    // (19, res_x, res_y, res_z), indexed the same way as the input. Nothing is
    // written to disk: the caller supplies the destination array and output()
    // fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class CahnHilliard
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_h,
                   py::array_t<float, py::array::c_style> par_u,
                   float tau_phi, float mobility, float beta, float kappa)
        {
            auto bh = par_h.request(), bu = par_u.request();
            if (bh.ndim != 4 || bh.shape[0] != 19)
                throw std::runtime_error("par_h must have shape (19, res_x, res_y, res_z)");
            if (bu.ndim != 4 || bu.shape[0] != 3)
                throw std::runtime_error("par_u must have shape (3, res_x, res_y, res_z)");
            for (int a = 0; a < 3; ++a)
                if (bu.shape[1 + a] != bh.shape[1 + a])
                    throw std::runtime_error("par_h and par_u disagree on the resolution");
            res_x_ = static_cast<int>(bh.shape[1]);
            res_y_ = static_cast<int>(bh.shape[2]);
            res_z_ = static_cast<int>(bh.shape[3]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            tau_phi_ = tau_phi;
            mobility_ = mobility;
            beta_ = beta;
            kappa_ = kappa;

            ck(cudaMalloc(&d_par_h_, sizeof(float) * 19 * num_cells_), "cudaMalloc par_h");
            ck(cudaMalloc(&d_par_u_, sizeof(float) * 3 * num_cells_), "cudaMalloc par_u");
            ck(cudaMalloc(&d_o_h_, sizeof(float) * 19 * num_cells_), "cudaMalloc o_h");
            ck(cudaMemcpy(d_par_h_, bh.ptr, sizeof(float) * 19 * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_h");
            ck(cudaMemcpy(d_par_u_, bu.ptr, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_u");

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
        // array of shape (19, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_h)
        {
            auto b = o_h.request();
            if (b.ndim != 4 || b.shape[0] != 19 || b.shape[1] != res_x_ ||
                b.shape[2] != res_y_ || b.shape[3] != res_z_)
                throw std::runtime_error("o_h must have shape (19, res_x, res_y, res_z)");
            ck(cudaMemcpy(b.ptr, d_o_h_, sizeof(float) * 19 * num_cells_,
                          cudaMemcpyDeviceToHost), "D2H o_h");
        }

        ~CahnHilliard()
        {
            release();
            cudaFree(d_par_h_);
            cudaFree(d_par_u_);
            cudaFree(d_o_h_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float tau_phi_ = 0.0f, mobility_ = 0.0f, beta_ = 0.0f, kappa_ = 0.0f;

        // Input device buffer, laid out exactly as par_h: float32,
        // (19, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_h_ = nullptr;
        // Input device buffer, laid out exactly as par_u: float32,
        // (3, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_u_ = nullptr;

        // Output device buffer, laid out exactly as o_h: float32,
        // (19, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_h_ = nullptr;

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
        // the input device buffers, write the output device buffer. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(cahn_hilliard_gen, m)
{
    m.doc() = "pybind11 + CUDA: one Cahn-Hilliard phase-field step of a two-phase D3Q19 LBM solver";

    py::class_<gen_impl::CahnHilliard>(m, "CahnHilliard")
        .def(py::init<>())
        .def("input", &gen_impl::CahnHilliard::input,
             py::arg("par_h"), py::arg("par_u"), py::arg("tau_phi"),
             py::arg("mobility"), py::arg("beta"), py::arg("kappa"),
             "Input the phase-field distributions par_h and the velocity field"
             " par_u and the scalar parameters, copy the arrays to the device,"
             " keep the scalars, and allocate.")
        .def("exec", &gen_impl::CahnHilliard::exec,
             "Run one full phase-field step on the GPU and return its GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::CahnHilliard::output,
             py::arg("o_h"),
             "Output the stepped distributions back into a numpy array of "
             "shape (19, res_x, res_y, res_z).");
}
