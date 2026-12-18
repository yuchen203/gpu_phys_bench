#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Builds a signed distance field from particles: every particle carries a
    // sphere, the surface is the union of those spheres, and the field is the
    // signed distance to that union, clamped to a narrow band.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32, C-contiguous and of shape (3, num_particles), so a
    // component runs contiguously over particles. Row 0 is the x component,
    // row 1 y, row 2 z. The particle count is inferred from the shape.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //
    // The cell resolution (res_x, res_y, res_z) and the physical domain length
    // len_y come alongside it. The grid spacing follows as ds = len_y / res_y,
    // with x and z assumed to share that spacing, so dividing a position by ds
    // puts it in grid units. The grid is not periodic. A valid input has at
    // least one particle, and every particle lies inside the domain,
    // [0, res_x * ds] x [0, res_y * ds] x [0, res_z * ds].
    //
    // Every sphere has radius r = 0.5 * ds. The signed distance to a union is
    // the minimum over its members, so at a sample point x
    //
    //   phi(x) = min over particles p of ( |x - x_p| - r )
    //
    // negative inside a sphere and positive outside, and the result is clamped
    // to [-3 * ds, 3 * ds].
    //
    // phi is never below -r = -0.5 * ds, so only the upper bound of the clamp
    // can take effect: a sample farther than 3 * ds from every sphere holds
    // exactly 3 * ds. The clamp is also what bounds the work -- a particle more
    // than 3 * ds + r away from a sample cannot change that sample's clamped
    // value, so it can be skipped.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (res_x, res_y, res_z), cell-centered: cell
    // (i, j, k) holds the clamped distance at its own centre, which in grid
    // units sits at (i + 0.5, j + 0.5, k + 0.5). Nothing is written to disk:
    // the caller supplies the destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class ParticleSdf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the array into
        // a device buffer of the same layout, allocate a device buffer for the
        // output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y)
        {
            auto bp = par_p.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            len_y_ = len_y;

            const size_t p_bytes = sizeof(float) * 3 * num_particles_;
            const size_t sdf_bytes = sizeof(float) * res_x_ * res_y_ * res_z_;
            ck(cudaMalloc(&d_par_p_, p_bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_o_sdf_, sdf_bytes), "cudaMalloc o_sdf");
            ck(cudaMemcpy(d_par_p_, bp.ptr, p_bytes, cudaMemcpyHostToDevice), "H2D par_p");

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
        // array of shape (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_sdf)
        {
            auto bs = o_sdf.request();
            if (bs.ndim != 3 || bs.shape[0] != res_x_ || bs.shape[1] != res_y_ ||
                bs.shape[2] != res_z_)
                throw std::runtime_error("o_sdf must have shape (res_x, res_y, res_z)");
            const size_t sdf_bytes = sizeof(float) * res_x_ * res_y_ * res_z_;
            ck(cudaMemcpy(bs.ptr, d_o_sdf_, sdf_bytes, cudaMemcpyDeviceToHost), "D2H o_sdf");
        }

        ~ParticleSdf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_o_sdf_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Output device buffer, laid out exactly as o_sdf: float32,
        // (res_x, res_y, res_z), row-major. compute() writes the result here.
        float *d_o_sdf_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_particles_, the resolution and the scalar parameters. Allocation
        // only: no kernel launches, copies, memsets or other GPU work, no
        // device, stream or kernel configuration, no creation of streams,
        // events, CUDA graphs or library handles, and nothing that reads the
        // input data. Size queries that launch nothing and read-only property
        // queries are fine. Storage sized by the input data belongs in
        // compute() (timed), or reserve a bound here.
        void allocate() {}

        // compute(): the whole field construction, run between exec()'s CUDA
        // events. Read the input device buffer, write the output device
        // buffer. All of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(particle_sdf_gen, m)
{
    m.doc() = "pybind11 + CUDA: signed distance field from a union of particle spheres";

    py::class_<gen_impl::ParticleSdf>(m, "ParticleSdf")
        .def(py::init<>())
        .def("input", &gen_impl::ParticleSdf::input,
             py::arg("par_p"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"),
             "Input the particle positions par_p, the cell resolution and "
             "len_y (ds = len_y / res_y), copy the array to the device, keep "
             "the scalars, and allocate.")
        .def("exec", &gen_impl::ParticleSdf::exec,
             "Build the signed distance field on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::ParticleSdf::output,
             py::arg("o_sdf"),
             "Output the clamped signed distance field back into a numpy "
             "array.");
}
