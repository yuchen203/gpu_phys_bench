#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Advances a set of MPM particles by one semi-implicit (linearised
    // backward Euler) time step: the particles scatter mass, momentum and
    // elastic force onto a cell-centered grid with a quadratic B-spline
    // kernel, the new grid velocity is solved for implicitly, and each
    // particle gathers back a new velocity and velocity gradient with which
    // its deformation gradient and position are advanced. The kernel, its
    // derivative, the constitutive model, the equation the solve must
    // satisfy and the update formulas are specified in the task description;
    // this block only pins the array formats. How the grid is stored
    // internally is unconstrained -- only the solved velocity it returns is.
    //
    // --- input format ------------------------------------------------------
    // The particle arrays are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z), in physical units
    //   par_u[c, n]  shape (3, num_particles): velocity of particle n
    //   par_F[r, n]  shape (9, num_particles): deformation gradient of
    //                particle n; row 3*a + b holds F[a][b], a and b over
    //                x, y, z
    //
    // The particle count is inferred from these shapes; the three arrays must
    // agree. The scalars are the cell resolution (res_x, res_y, res_z), the
    // physical y-length len_y, the timestep dt, the Lame parameters mu and la
    // (la stands for lambda, which C++ reserves), the particle mass p_mass,
    // the particle rest volume p_vol, and tol, the relative residual the
    // solve must reach. Dividing a position by ds = len_y / res_y
    // puts it in grid units, from which the base cell of a particle's 3x3x3
    // stencil is floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // The particle state after the step, in the same particle order as the
    // input: the new positions (3, num_particles), the new velocities
    // (3, num_particles), and the new deformation gradients
    // (9, num_particles) in the same row 3*a + b layout. Alongside it, the
    // grid velocity the solve settled on -- o_ux, o_uy, o_uz, each of shape
    // (res_x, res_y, res_z), zero at cells with no mass. It must be the same
    // field the particles gathered from: the solve's residual is defined on it.
    // Nothing is written to disk: the caller supplies the destination arrays
    // and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class MpmSemiImplicit
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> par_F,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y,
                   float dt,
                   float mu,
                   float la,
                   float p_mass,
                   float p_vol,
                   float tol)
        {
            auto bp = par_p.request(), bu = par_u.request(), bF = par_F.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != bp.shape[1])
                throw std::runtime_error("par_F must have shape (9, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            if (!(tol > 0.0f))
                throw std::runtime_error("tol must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            num_cells_ = static_cast<size_t>(res_x) * res_y * res_z;
            len_y_ = len_y;
            dt_ = dt;
            mu_ = mu;
            la_ = la;
            p_mass_ = p_mass;
            p_vol_ = p_vol;
            tol_ = tol;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, 3 * pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_o_p_, 3 * pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, 3 * pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_F_, 9 * pbytes), "cudaMalloc o_F");
            ck(cudaMalloc(&d_o_ux_, gbytes), "cudaMalloc o_ux");
            ck(cudaMalloc(&d_o_uy_, gbytes), "cudaMalloc o_uy");
            ck(cudaMalloc(&d_o_uz_, gbytes), "cudaMalloc o_uz");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_par_F_, bF.ptr, 9 * pbytes, cudaMemcpyHostToDevice), "H2D par_F");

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
        // (3, num_particles), deformation gradients o_F (9, num_particles) --
        // and the solved grid velocity o_ux, o_uy, o_uz, each
        // (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_F,
                    py::array_t<float, py::array::c_style> o_ux,
                    py::array_t<float, py::array::c_style> o_uy,
                    py::array_t<float, py::array::c_style> o_uz)
        {
            auto bp = o_p.request(), bu = o_u.request(), bF = o_F.request();
            auto bx = o_ux.request(), by = o_uy.request(), bz = o_uz.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != num_particles_)
                throw std::runtime_error("o_F must have shape (9, num_particles)");
            auto grid = [&](const py::buffer_info &b)
            {
                return b.ndim == 3 && b.shape[0] == res_x_ && b.shape[1] == res_y_ &&
                       b.shape[2] == res_z_;
            };
            if (!grid(bx))
                throw std::runtime_error("o_ux must have shape (res_x, res_y, res_z)");
            if (!grid(by))
                throw std::runtime_error("o_uy must have shape (res_x, res_y, res_z)");
            if (!grid(bz))
                throw std::runtime_error("o_uz must have shape (res_x, res_y, res_z)");
            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bF.ptr, d_o_F_, 9 * pbytes, cudaMemcpyDeviceToHost), "D2H o_F");
            ck(cudaMemcpy(bx.ptr, d_o_ux_, gbytes, cudaMemcpyDeviceToHost), "D2H o_ux");
            ck(cudaMemcpy(by.ptr, d_o_uy_, gbytes, cudaMemcpyDeviceToHost), "D2H o_uy");
            ck(cudaMemcpy(bz.ptr, d_o_uz_, gbytes, cudaMemcpyDeviceToHost), "D2H o_uz");
        }

        ~MpmSemiImplicit()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_F_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_F_);
            cudaFree(d_o_ux_);
            cudaFree(d_o_uy_);
            cudaFree(d_o_uz_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x * res_y * res_z
        float len_y_ = 0.0f, dt_ = 0.0f, mu_ = 0.0f, la_ = 0.0f;
        float p_mass_ = 0.0f, p_vol_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as par_p, par_u and par_F:
        // float32, (3, num_particles), (3, num_particles) and
        // (9, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;
        float *d_par_F_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_u and o_F:
        // float32, (3, num_particles), (3, num_particles) and
        // (9, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_u_ = nullptr;
        float *d_o_F_ = nullptr;

        // Output device buffers, laid out exactly as o_ux, o_uy and o_uz:
        // float32, (res_x, res_y, res_z), row-major. compute() writes the
        // solved grid velocity here.
        float *d_o_ux_ = nullptr;
        float *d_o_uy_ = nullptr;
        float *d_o_uz_ = nullptr;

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

        // compute(): the whole step, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(mpm_semi_implicit_gen, m)
{
    m.doc() = "pybind11 + CUDA: one semi-implicit (linearised backward Euler) MPM time step";

    py::class_<gen_impl::MpmSemiImplicit>(m, "MpmSemiImplicit")
        .def(py::init<>())
        .def("input", &gen_impl::MpmSemiImplicit::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_F"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("mu"), py::arg("la"),
             py::arg("p_mass"), py::arg("p_vol"), py::arg("tol"),
             "Input the particle positions par_p, velocities par_u and "
             "deformation gradients par_F, set the cell resolution, len_y (ds "
             "= len_y / res_y), the timestep dt, the Lame parameters mu and "
             "la, the particle mass p_mass and rest volume p_vol, and tol, the"
             " relative residual the solve must reach, copy the arrays to the "
             "device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::MpmSemiImplicit::exec,
             "Run one semi-implicit MPM time step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::MpmSemiImplicit::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_F"),
             py::arg("o_ux"), py::arg("o_uy"), py::arg("o_uz"),
             "Output the updated particle positions, velocities and "
             "deformation gradients, and the solved grid velocity, back into "
             "numpy arrays.");
}
