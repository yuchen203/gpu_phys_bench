#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Evaluates the continuum surface force model of surface tension on a
    // uniform cell-centered grid of shape (res_x, res_y, res_z), from an
    // interface given as a signed distance field. The force is spread over a
    // narrow band straddling the interface and is exactly zero outside it.
    //
    // --- input format ------------------------------------------------------
    // phi is 3D of shape (res_x, res_y, res_z), float32, where [i, j, k] is the
    // cell at spatial index (x, y, z). The resolution is inferred from that
    // shape.
    //
    //   phi[i,j,k]    the signed distance to the interface at the cell centre,
    //                 negative inside the liquid, positive outside
    //
    // The grid spacing is ds = len_y / res_y, with the x and z directions
    // assumed to have the same spacing. band is the half-width of the force
    // band in cells, so the band half-width in physical units is
    // eps = band * ds. sigma is the surface tension coefficient.
    //
    // --- the step ----------------------------------------------------------
    // At each cell, with all differences central and divided by 2 * ds, and
    // with every phi index outside the grid replaced by the nearest in-range
    // index along each axis independently (phi is replicated; a neighbour's
    // n just outside the grid is formed there from that replicated phi, not
    // copied from the nearest in-range cell):
    //
    //   g     = grad phi
    //   n     = g / |g|   when |g| > 1e-12, and 0 otherwise
    //   kappa = div n     (each neighbour's n formed from its own gradient,
    //                      so kappa reads phi at nineteen distinct cells)
    //   delta = (1 / (2 * eps)) * (1 + cos(pi * phi / eps))  for |phi| <= eps,
    //           and 0 otherwise
    //   f     = -sigma * kappa * delta * n
    //
    // The leading minus sign is what makes the force pull a drop together
    // rather than push it apart: a sphere of radius R has kappa = 2 / R > 0
    // with n pointing outward, so f points inward.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (3, res_x, res_y, res_z) holding the surface
    // tension force per unit volume, component c at [c, i, j, k] for c = 0, 1,
    // 2 along x, y, z. delta is zero wherever |phi| > eps, so the force is
    // exactly zero at every cell outside the band and the array must hold zero
    // there. Nothing is written to disk: the caller supplies the destination
    // array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class SurfaceTensionSdf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the level set
        // into a device buffer of the same layout, allocate a device buffer
        // for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> phi,
                   float len_y, float band, float sigma)
        {
            auto bp = phi.request();
            if (bp.ndim != 3 || bp.shape[0] < 1 || bp.shape[1] < 1 || bp.shape[2] < 1)
                throw std::runtime_error("phi must have shape (res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bp.shape[0]);
            res_y_ = static_cast<int>(bp.shape[1]);
            res_z_ = static_cast<int>(bp.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            len_y_ = len_y;
            band_ = band;
            sigma_ = sigma;

            const size_t bytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_phi_, bytes), "cudaMalloc phi");
            ck(cudaMalloc(&d_o_f_, 3 * bytes), "cudaMalloc o_f");
            ck(cudaMemcpy(d_phi_, bp.ptr, bytes, cudaMemcpyHostToDevice), "H2D phi");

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
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 3 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (3, res_x, res_y, res_z)");
            ck(cudaMemcpy(bf.ptr, d_o_f_, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyDeviceToHost),
               "D2H o_f");
        }

        ~SurfaceTensionSdf()
        {
            release();
            cudaFree(d_phi_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x * res_y * res_z
        float len_y_ = 0.0f, band_ = 0.0f, sigma_ = 0.0f;

        // Input device buffer, laid out exactly as phi: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_phi_ = nullptr;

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

PYBIND11_MODULE(surface_tension_sdf_gen, m)
{
    m.doc() = "pybind11 + CUDA: continuum surface force surface tension on a level set";

    py::class_<gen_impl::SurfaceTensionSdf>(m, "SurfaceTensionSdf")
        .def(py::init<>())
        .def("input", &gen_impl::SurfaceTensionSdf::input,
             py::arg("phi"), py::arg("len_y"), py::arg("band"), py::arg("sigma"),
             "Input the signed distance field phi and the scalar parameters, "
             "copy the array to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::SurfaceTensionSdf::exec,
             "Evaluate the surface tension force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::SurfaceTensionSdf::output,
             py::arg("o_f"),
             "Output the surface tension force back into a numpy array of "
             "shape (3, res_x, res_y, res_z), zero outside the band.");
}
