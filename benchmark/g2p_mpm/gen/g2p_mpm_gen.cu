#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Advances the particle state of an MPM step from a cell-centered grid
    // velocity field: each particle interpolates its new velocity with a
    // quadratic B-spline, evaluates the velocity gradient from the kernel
    // derivative, and updates its deformation gradient and position over one
    // timestep -- the G2P half of an MPM step. The kernel, its derivative,
    // the gradient definition and the update formulas are specified in the
    // task description; this block only pins the array formats.
    //
    // --- input format ------------------------------------------------------
    // The particle arrays are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z), in physical units
    //   par_F[r, n]  shape (9, num_particles): deformation gradient of
    //                particle n; row 3*a + b holds F[a][b], a and b over
    //                x, y, z
    //
    // No particle velocity is input: the transfer replaces it outright with
    // the interpolated grid velocity. The grid fields u_x, u_y, u_z are
    // float32 arrays of shape (res_x, res_y, res_z); the resolution is
    // inferred from them and the three must agree. The scalars are the
    // physical y-length len_y and the timestep dt. Dividing a position by
    // ds = len_y / res_y puts it in grid units, from which the base cell of a
    // particle's 3x3x3 stencil is floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // The updated particle state, in the same particle order as the input:
    // the new positions (3, num_particles), the new velocities
    // (3, num_particles), and the new deformation gradients
    // (9, num_particles) in the same row 3*a + b layout. Nothing is written
    // to disk: the caller supplies the destination arrays and output() fills
    // them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class G2pMpm
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_F,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y,
                   float dt)
        {
            auto bp = par_p.request(), bF = par_F.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != bp.shape[1])
                throw std::runtime_error("par_F must have shape (9, num_particles)");
            if (bx.ndim != 3)
                throw std::runtime_error("u_x must have shape (res_x, res_y, res_z)");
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
            dt_ = dt;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_u_x_, gbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, gbytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, gbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_p_, 3 * pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, 3 * pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_F_, 9 * pbytes), "cudaMalloc o_F");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_F_, bF.ptr, 9 * pbytes, cudaMemcpyHostToDevice), "H2D par_F");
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

        // (3) output: copy the output device buffers into the provided numpy
        // arrays -- positions o_p (3, num_particles), velocities o_u
        // (3, num_particles), deformation gradients o_F (9, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_F)
        {
            auto bp = o_p.request(), bu = o_u.request(), bF = o_F.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != num_particles_)
                throw std::runtime_error("o_F must have shape (9, num_particles)");
            const size_t pbytes = sizeof(float) * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bF.ptr, d_o_F_, 9 * pbytes, cudaMemcpyDeviceToHost), "D2H o_F");
        }

        ~G2pMpm()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_F_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_F_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0; // inferred from u_x's shape
        size_t num_cells_ = 0;                  // res_x * res_y * res_z
        float len_y_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_F: float32,
        // (3, num_particles) and (9, num_particles), row-major. compute() may
        // overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_F_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_u and o_F:
        // float32, (3, num_particles), (3, num_particles) and
        // (9, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_u_ = nullptr;
        float *d_o_F_ = nullptr;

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

        // compute(): the whole update, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(g2p_mpm_gen, m)
{
    m.doc() = "pybind11 + CUDA: MPM grid-to-particle update";

    py::class_<gen_impl::G2pMpm>(m, "G2pMpm")
        .def(py::init<>())
        .def("input", &gen_impl::G2pMpm::input,
             py::arg("par_p"), py::arg("par_F"),
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"), py::arg("dt"),
             "Input the particle positions par_p and deformation gradients "
             "par_F, the grid velocity fields u_x, u_y, u_z (resolution "
             "inferred from their shapes), len_y (ds = len_y / res_y) and the "
             "timestep dt, copy the arrays to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &gen_impl::G2pMpm::exec,
             "Run the grid-to-particle update on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::G2pMpm::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_F"),
             "Output the updated particle positions, velocities and "
             "deformation gradients back into numpy arrays.");
}
