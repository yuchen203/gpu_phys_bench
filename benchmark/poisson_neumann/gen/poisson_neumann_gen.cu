#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Solves a Poisson-type system A x = b on a uniform cell-centered grid of
    // shape (res_x, res_y, res_z), with a preconditioned Conjugate Gradient
    // iteration starting from a zero initial guess. Only a subset of the cells
    // are active degrees of freedom; the rest carry no equation.
    //
    // --- input format ------------------------------------------------------
    // Every array is 3D of shape (res_x, res_y, res_z), where [i, j, k] is the
    // cell at spatial index (x, y, z). The resolution is inferred from the
    // shapes; all six arrays must agree. a_diag, a_x, a_y, a_z and b are
    // float32; is_dof is bool.
    //
    //   a_diag[i,j,k]  the diagonal entry of A at cell (i, j, k)
    //   a_x[i,j,k]     the matrix entry coupling (i, j, k) to (i+1, j, k)
    //   a_y[i,j,k]     the matrix entry coupling (i, j, k) to (i, j+1, k)
    //   a_z[i,j,k]     the matrix entry coupling (i, j, k) to (i, j, k+1)
    //   b[i,j,k]       the right-hand side
    //   is_dof[i,j,k]  true when the cell is an active degree of freedom
    //
    // A is symmetric, so the entry coupling (i, j, k) to (i-1, j, k) is
    // a_x[i-1, j, k], and likewise along y and z. A coupling whose neighbour
    // would fall outside the grid is absent from the system: its entry, at the
    // last index along that axis, is present in the array but zero.
    //
    // Sign convention: a_x, a_y and a_z hold the actual signed matrix entries,
    // not positive coupling magnitudes. For the standard discrete Poisson
    // operator the off-diagonals are negative (e.g. -1 on a unit grid for an
    // interior face) and the diagonal is positive, so
    //
    //   (A x)[I] = a_diag[I] * x[I] + sum over neighbours of a_off * x[nbr]
    //
    // with a plus sign in front of the off-diagonal sum.
    //
    // Cells where is_dof is false hold no unknown: their row is not part of the
    // system, and they contribute nothing to an active cell's equation.
    //
    // --- pure Neumann boundary conditions -----------------------------------
    // The normal derivative is zero on every boundary, both at the edge of the
    // grid and at the interface with inactive cells. That makes every active
    // row sum to zero, up to FP32 rounding: a cell's diagonal is the sum of the
    // magnitudes of the couplings it keeps, so on a unit grid a cell with six
    // active neighbours has a_diag = 6 while a cell with three has a_diag = 3.
    // Where a coupling is dropped the diagonal drops with it -- a dropped
    // coupling means no flux across that face, not a known value beyond it.
    //
    // Since no boundary prescribes a value, A is singular: it annihilates any
    // function that is constant on the active set. The active cells form a
    // single connected component, so that null space is exactly
    // one-dimensional, spanned by the vector that is 1 on active cells and 0
    // elsewhere. Two things follow:
    //
    //   - b is compatible: it sums to zero over the active cells, so a solution
    //     exists. It is only compatible to within floating-point rounding, and
    //     the resulting component along the null space must not be allowed to
    //     grow as the iteration proceeds.
    //   - x is determined only up to an additive constant, which is why the
    //     output below is pinned to a particular representative.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of the same shape (res_x, res_y, res_z) holding the
    // solution x, normalized to have zero mean over the active cells. The value
    // at every cell where is_dof is false must be set to zero. Nothing is
    // written to disk: the caller supplies the destination array and output()
    // fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class PoissonNeumann
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> a_diag,
                   py::array_t<float, py::array::c_style> a_x,
                   py::array_t<float, py::array::c_style> a_y,
                   py::array_t<float, py::array::c_style> a_z,
                   py::array_t<float, py::array::c_style> b,
                   py::array_t<bool, py::array::c_style> is_dof,
                   float tol)
        {
            auto bd = a_diag.request(), bx = a_x.request(), by = a_y.request(),
                 bz = a_z.request(), bb = b.request(), bm = is_dof.request();
            if (bd.ndim != 3)
                throw std::runtime_error("a_diag must have shape (res_x, res_y, res_z)");
            auto same = [&](const py::buffer_info &o) {
                return o.ndim == 3 && o.shape[0] == bd.shape[0] &&
                       o.shape[1] == bd.shape[1] && o.shape[2] == bd.shape[2];
            };
            if (!same(bx))
                throw std::runtime_error("a_x must have shape (res_x, res_y, res_z)");
            if (!same(by))
                throw std::runtime_error("a_y must have shape (res_x, res_y, res_z)");
            if (!same(bz))
                throw std::runtime_error("a_z must have shape (res_x, res_y, res_z)");
            if (!same(bb))
                throw std::runtime_error("b must have shape (res_x, res_y, res_z)");
            if (!same(bm))
                throw std::runtime_error("is_dof must have shape (res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bd.shape[0]);
            res_y_ = static_cast<int>(bd.shape[1]);
            res_z_ = static_cast<int>(bd.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            tol_ = tol;

            const size_t fbytes = sizeof(float) * num_cells_;
            const size_t mbytes = sizeof(bool) * num_cells_;
            ck(cudaMalloc(&d_a_diag_, fbytes), "cudaMalloc a_diag");
            ck(cudaMalloc(&d_a_x_, fbytes), "cudaMalloc a_x");
            ck(cudaMalloc(&d_a_y_, fbytes), "cudaMalloc a_y");
            ck(cudaMalloc(&d_a_z_, fbytes), "cudaMalloc a_z");
            ck(cudaMalloc(&d_b_, fbytes), "cudaMalloc b");
            ck(cudaMalloc(&d_is_dof_, mbytes), "cudaMalloc is_dof");
            ck(cudaMalloc(&d_x_, fbytes), "cudaMalloc x");
            ck(cudaMemcpy(d_a_diag_, bd.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_diag");
            ck(cudaMemcpy(d_a_x_, bx.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_x");
            ck(cudaMemcpy(d_a_y_, by.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_y");
            ck(cudaMemcpy(d_a_z_, bz.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_z");
            ck(cudaMemcpy(d_b_, bb.ptr, fbytes, cudaMemcpyHostToDevice), "H2D b");
            ck(cudaMemcpy(d_is_dof_, bm.ptr, mbytes, cudaMemcpyHostToDevice), "H2D is_dof");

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
        // array, of shape (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> x)
        {
            auto bx = x.request();
            if (bx.ndim != 3 || bx.shape[0] != res_x_ || bx.shape[1] != res_y_ ||
                bx.shape[2] != res_z_)
                throw std::runtime_error("x must have shape (res_x, res_y, res_z)");
            ck(cudaMemcpy(bx.ptr, d_x_, sizeof(float) * num_cells_, cudaMemcpyDeviceToHost),
               "D2H x");
        }

        ~PoissonNeumann()
        {
            release();
            cudaFree(d_a_diag_);
            cudaFree(d_a_x_);
            cudaFree(d_a_y_);
            cudaFree(d_a_z_);
            cudaFree(d_b_);
            cudaFree(d_is_dof_);
            cudaFree(d_x_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float tol_ = 0.0f;

        // Input device buffers, laid out exactly as a_diag, a_x, a_y, a_z and
        // b: float32, (res_x, res_y, res_z), row-major. compute() may
        // overwrite them.
        float *d_a_diag_ = nullptr;
        float *d_a_x_ = nullptr;
        float *d_a_y_ = nullptr;
        float *d_a_z_ = nullptr;
        float *d_b_ = nullptr;

        // Input device buffer, laid out exactly as is_dof: bool (one byte per
        // cell), (res_x, res_y, res_z), row-major. compute() may overwrite it.
        bool *d_is_dof_ = nullptr;

        // Output device buffer, laid out exactly as x: float32,
        // (res_x, res_y, res_z), row-major. compute() writes the result here,
        // zero at every non-DoF cell.
        float *d_x_ = nullptr;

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

        // compute(): the whole solve, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffer. All of
        // the algorithm's work happens here, on every call -- the zero-mean
        // shift included.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(poisson_neumann_gen, m)
{
    m.doc() = "pybind11 + CUDA: preconditioned CG solver for a Poisson-type system";

    py::class_<gen_impl::PoissonNeumann>(m, "PoissonNeumann")
        .def(py::init<>())
        .def("input", &gen_impl::PoissonNeumann::input,
             py::arg("a_diag"), py::arg("a_x"), py::arg("a_y"), py::arg("a_z"),
             py::arg("b"), py::arg("is_dof"), py::arg("tol"),
             "Input the system arrays a_diag, a_x, a_y, a_z, the right-hand "
             "side b, the DoF mask is_dof and the relative-residual tolerance,"
             " copy the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::PoissonNeumann::exec,
             "Run the preconditioned CG solve on the GPU, leaving the solution "
             "normalized to zero mean over the active cells, and return its "
             "GPU time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::PoissonNeumann::output,
             py::arg("x"),
             "Output the solution back into a numpy array, zero at non-DoF "
             "cells.");
}
