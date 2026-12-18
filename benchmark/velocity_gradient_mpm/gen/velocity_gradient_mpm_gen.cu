#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Evaluates the velocity gradient at every particle from a cell-centered
    // grid velocity field, using a quadratic B-spline kernel -- the gradient
    // half of an MPM transfer. The kernel, its derivative and the gradient
    // formula are specified in the task description; this block only pins the
    // array formats.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32, C-contiguous and of shape (3, num_particles), so a
    // component runs contiguously over particles. Row 0 is the x component,
    // row 1 y, row 2 z. The particle count is inferred from the shape.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //
    // u_x, u_y, u_z are float32, each of shape (res_x, res_y, res_z), all
    // sampled at the cell centres (i + 0.5, j + 0.5, k + 0.5) in grid units.
    // The cell resolution is inferred from those shapes; the three arrays
    // must agree. Dividing a position by ds = len_y / res_y puts it in grid
    // units, from which the base cell of a particle's 3x3x3 stencil is
    // floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (9, num_particles): row 3*a + b holds
    // G[a][b] = d(v_a)/d(x_b), a and b running over x, y, z, in physical
    // units. Nothing is written to disk: the caller supplies the destination
    // array and output() fills it.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class VelocityGradientMpm
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y)
        {
            auto bp = par_p.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bx.ndim != 3)
                throw std::runtime_error("u_x must have shape (res_x, res_y, res_z)");
            if (bx.shape[0] < 3 || bx.shape[1] < 3 || bx.shape[2] < 3)
                throw std::runtime_error("grid must be at least 3 cells on every axis");
            if (by.ndim != 3 || by.shape != bx.shape)
                throw std::runtime_error("u_y must have shape (res_x, res_y, res_z)");
            if (bz.ndim != 3 || bz.shape != bx.shape)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z)");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(bx.shape[0]);
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_u_x_, gbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, gbytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, gbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_grad_, 9 * pbytes), "cudaMalloc o_grad");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_u_x_, bx.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_z");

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
        // array of shape (9, num_particles).
        void output(py::array_t<float, py::array::c_style> o_grad)
        {
            auto bg = o_grad.request();
            if (bg.ndim != 2 || bg.shape[0] != 9 || bg.shape[1] != num_particles_)
                throw std::runtime_error("o_grad must have shape (9, num_particles)");
            ck(cudaMemcpy(bg.ptr, d_o_grad_, sizeof(float) * 9 * num_particles_,
                          cudaMemcpyDeviceToHost),
               "D2H o_grad");
        }

        ~VelocityGradientMpm()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_grad_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0; // inferred from u_x's shape
        size_t num_cells_ = 0;                  // res_x * res_y * res_z
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffer, laid out exactly as o_grad: float32,
        // (9, num_particles), row-major. compute() writes the result here.
        float *d_o_grad_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_particles_, the grid resolution and the scalar parameters.
        // Allocation only: no kernel launches, copies, memsets or other GPU
        // work, no device, stream or kernel configuration, no creation of
        // streams, events, CUDA graphs or library handles, and nothing that
        // reads the input data. Size queries that launch nothing and read-only
        // property queries are fine. Storage sized by the input data belongs
        // in compute() (timed), or reserve a bound here.
        void allocate() {}

        // compute(): the whole evaluation, run between exec()'s CUDA events.
        // Read the input device buffers, write the output device buffer. All
        // of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(velocity_gradient_mpm_gen, m)
{
    m.doc() = "pybind11 + CUDA: quadratic B-spline velocity gradient at particles";

    py::class_<gen_impl::VelocityGradientMpm>(m, "VelocityGradientMpm")
        .def(py::init<>())
        .def("input", &gen_impl::VelocityGradientMpm::input,
             py::arg("par_p"),
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"),
             "Input the particle positions par_p and the cell-centered "
             "velocity field u_x, u_y, u_z and len_y (ds = len_y / res_y), "
             "copy the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::VelocityGradientMpm::exec,
             "Evaluate the velocity gradient at every particle on the GPU and "
             "return the GPU time in milliseconds (measured with CUDA "
             "events around compute()).")
        .def("output", &gen_impl::VelocityGradientMpm::output,
             py::arg("o_grad"),
             "Output the per-particle velocity gradients, shape "
             "(9, num_particles) with row 3*a+b holding d(v_a)/d(x_b), back "
             "into a numpy array.");
}
