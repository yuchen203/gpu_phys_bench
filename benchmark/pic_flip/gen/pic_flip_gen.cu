#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // One full step of a PIC/FLIP fluid solver: the particles are scattered onto
    // a MAC grid, the grid is accelerated by gravity and stopped at the walls,
    // the pressure that makes it divergence-free is solved for and taken out,
    // the particles read the result back with a PIC/FLIP blend, and then move.
    // The scheme, the order the stages run in and what happens at a node that
    // received no mass are all specified in the task description; this block
    // only pins the array formats.
    //
    // --- input format ------------------------------------------------------
    // Both particle arrays are float32, C-contiguous and of shape
    // (3, num_particles), so a component runs contiguously over particles. Row
    // 0 is the x component, row 1 y, row 2 z. The particle count is inferred
    // from the shapes; the two arrays must agree.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //   par_u[c, n]  velocity of particle n along axis c, at the start of the
    //                step
    //
    // The cell resolution (res_x, res_y, res_z) and the physical domain length
    // len_y come alongside them. The grid spacing follows as ds = len_y / res_y,
    // with x and z assumed to share that spacing, so dividing a position by ds
    // puts it in grid units. dt is the timestep, gravity its magnitude along
    // -y, alpha the PIC/FLIP blend, 0 for pure PIC and 1 for pure FLIP, and tol
    // the relative residual the pressure system is solved to.
    //
    // The three face-centered fields hold their samples at different places:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // Apply a field's own offset to the grid-unit position before computing the
    // trilinear weights, both on the way out and on the way back, so the 2x2x2
    // stencil is the one surrounding the particle in that field's index space.
    //
    // None of the grid is part of the interface. The step needs two velocity
    // grids at once -- the one the scatter produced and the one the update left,
    // since the FLIP term is the difference between them -- plus the mass
    // accumulators, the level set and the fluid marker it defines, the pressure
    // and whatever the solver wants, and all of it is yours to allocate. How
    // the pressure system is stored and which solver reaches the tolerance
    // are yours to choose; the system itself and the tolerance are not.
    //
    // --- output format -----------------------------------------------------
    // Two float32 arrays of shape (3, num_particles) in the same
    // component-major layout as the inputs: the advected positions and the
    // updated velocities, in the same particle order. Nothing is written to
    // disk: the caller supplies the destination arrays and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class PicFlip
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y,
                   float dt,
                   float gravity,
                   float alpha,
                   float tol)
        {
            auto bp = par_p.request(), bu = par_u.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            len_y_ = len_y;
            dt_ = dt;
            gravity_ = gravity;
            alpha_ = alpha;
            tol_ = tol;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_o_p_, pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");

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
        // arrays, each of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u)
        {
            auto bp = o_p.request(), bu = o_u.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
        }

        ~PicFlip()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f, dt_ = 0.0f, gravity_ = 0.0f;
        float alpha_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Output device buffers, laid out exactly as o_p and o_u: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_u_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_particles_, the grid resolution res_x_/res_y_/res_z_ and the
        // scalar parameters. Allocation only: no kernel launches, copies,
        // memsets or other GPU work, no device, stream or kernel
        // configuration, no creation of streams, events, CUDA graphs or
        // library handles, and nothing that reads the input data. Size queries
        // that launch nothing and read-only property queries are fine. Storage
        // sized by the input data belongs in compute() (timed), or reserve a
        // bound here.
        void allocate() {}

        // compute(): the whole step, run between exec()'s CUDA events.
        // Read the input device buffers, write the output device buffers. All
        // of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(pic_flip_gen, m)
{
    m.doc() = "pybind11 + CUDA: one PIC/FLIP step on a MAC grid";

    py::class_<gen_impl::PicFlip>(m, "PicFlip")
        .def(py::init<>())
        .def("input", &gen_impl::PicFlip::input,
             py::arg("par_p"), py::arg("par_u"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("gravity"), py::arg("alpha"),
             py::arg("tol"),
             "Input the particle positions par_p and velocities par_u, the "
             "cell resolution, len_y (ds = len_y / res_y), dt, gravity, the "
             "PIC/FLIP blend alpha and the pressure tolerance tol, copy the "
             "arrays to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::PicFlip::exec,
             "Run one PIC/FLIP step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::PicFlip::output,
             py::arg("o_p"), py::arg("o_u"),
             "Output the advected positions and the updated velocities back "
             "into numpy arrays.");
}
