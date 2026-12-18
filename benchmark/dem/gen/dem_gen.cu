#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs one full timestep of a DEM sand simulator: the contact search, the
    // normal and tangential contact force of every overlapping pair with the
    // torque each makes about the two grain centres, gravity, and a
    // semi-implicit Euler advance of position, velocity and spin. The contact
    // model, the sign conventions, the accumulation and the integrator are
    // specified in the task description; this block pins the array formats
    // and summarises the step. Nothing constrains how contacts are found, or
    // how the stages are organised between them.
    //
    // --- input format ------------------------------------------------------
    // Every array is float32 and C-contiguous:
    //
    //   par_p[c, i]  shape (3, num_particles): component c of grain i's
    //                position, c = 0, 1, 2 for x, y, z
    //   par_v[c, i]  shape (3, num_particles): component c of its velocity
    //   par_w[c, i]  shape (3, num_particles): component c of its angular
    //                velocity
    //   par_r[i]     shape (num_particles,): its radius
    //
    // The grain count is inferred from those shapes, which must agree. The
    // radii are not all equal, so the distance at which two grains touch is the
    // sum of their own two radii and not a single number. The scalars are the
    // spring constant k_n, the normal damping gamma_n, the tangential damping
    // gamma_t, the friction coefficient mu, the density, the gravity magnitude
    // and the timestep dt.
    //
    // The grains are spheres of uniform density, so mass and inertia are not
    // passed in: m = (4/3) pi r^3 * density and I = (2/5) m r^2.
    //
    // --- the step ----------------------------------------------------------
    // Writing x for position (par_p), for an ordered pair (i, j) with
    // d = x_i - x_j, dist = |d| and delta = r_i + r_j - dist, the pair is in
    // contact when delta > 0, and then
    //
    //   n     = d / dist
    //   v_rel = (v_i - v_j) - (r_i w_i + r_j w_j) x n
    //   v_n   = v_rel . n,   v_t = v_rel - v_n n
    //   fn    = max(k_n delta - gamma_n v_n, 0)
    //   F_t   = -min(gamma_t |v_t|, mu fn) * v_t / |v_t|   (zero when |v_t| = 0)
    //   F_ij  = fn * n + F_t
    //
    // contributing +F_ij to grain i's force and -F_ij to grain j's, and
    // -r_i (n x F_t) and -r_j (n x F_t) to their torques. Each contact (each
    // unordered pair) counts once: F_ji = -F_ij, so (j, i) is the same
    // contact, not a second one. Then, with
    // g = (0, -gravity, 0),
    //
    //   v_new = v + dt (F/m + g)
    //   w_new = w + dt (T/I)
    //   x_new = x + dt v_new        <- the new velocity, not the old one
    //
    // Every force is formed from the state the step began with, so no grain
    // sees another's updated velocity or position.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays, in the same grain order as the input: o_p and o_v
    // of shape (3, num_particles) holding the position and velocity after the
    // step, and o_w of the same shape holding the angular velocity. A grain
    // touching nothing still takes the gravity term and keeps its spin. Nothing
    // is written to disk: the caller supplies the destination arrays and
    // output() fills them.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class Dem
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_w,
                   py::array_t<float, py::array::c_style> par_r,
                   float k_n, float gamma_n, float gamma_t, float mu,
                   float density, float gravity, float dt)
        {
            auto bp = par_p.request(), bv = par_v.request(), bw = par_w.request(),
                 br = par_r.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            if (bw.ndim != 2 || bw.shape[0] != 3 || bw.shape[1] != bp.shape[1])
                throw std::runtime_error("par_w must have shape (3, num_particles)");
            if (br.ndim != 1 || br.shape[0] != bp.shape[1])
                throw std::runtime_error("par_r must have shape (num_particles,)");
            if (bp.shape[1] <= 0)
                throw std::runtime_error("num_particles must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            k_n_ = k_n;
            gamma_n_ = gamma_n;
            gamma_t_ = gamma_t;
            mu_ = mu;
            density_ = density;
            gravity_ = gravity;
            dt_ = dt;

            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            const size_t bytes1 = sizeof(float) * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes3), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes3), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_w_, bytes3), "cudaMalloc par_w");
            ck(cudaMalloc(&d_par_r_, bytes1), "cudaMalloc par_r");
            ck(cudaMalloc(&d_o_p_, bytes3), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_v_, bytes3), "cudaMalloc o_v");
            ck(cudaMalloc(&d_o_w_, bytes3), "cudaMalloc o_w");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_w_, bw.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_w");
            ck(cudaMemcpy(d_par_r_, br.ptr, bytes1, cudaMemcpyHostToDevice), "H2D par_r");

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
                    py::array_t<float, py::array::c_style> o_v,
                    py::array_t<float, py::array::c_style> o_w)
        {
            auto bp = o_p.request(), bv = o_v.request(), bw = o_w.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            if (bw.ndim != 2 || bw.shape[0] != 3 || bw.shape[1] != num_particles_)
                throw std::runtime_error("o_w must have shape (3, num_particles)");
            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes3, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes3, cudaMemcpyDeviceToHost), "D2H o_v");
            ck(cudaMemcpy(bw.ptr, d_o_w_, bytes3, cudaMemcpyDeviceToHost), "D2H o_w");
        }

        ~Dem()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_par_w_);
            cudaFree(d_par_r_);
            cudaFree(d_o_p_);
            cudaFree(d_o_v_);
            cudaFree(d_o_w_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float k_n_ = 0.0f, gamma_n_ = 0.0f, gamma_t_ = 0.0f, mu_ = 0.0f;
        float density_ = 0.0f, gravity_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p, par_v and par_w:
        // float32, (3, num_particles), row-major. compute() may overwrite
        // them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;
        float *d_par_w_ = nullptr;

        // Input device buffer, laid out exactly as par_r: float32,
        // (num_particles,). compute() may overwrite it.
        float *d_par_r_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_v and o_w:
        // float32, (3, num_particles), row-major. compute() writes the result
        // here.
        float *d_o_p_ = nullptr;
        float *d_o_v_ = nullptr;
        float *d_o_w_ = nullptr;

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
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(dem_gen, m)
{
    m.doc() = "pybind11 + CUDA: one full timestep of a DEM sand simulator";

    py::class_<gen_impl::Dem>(m, "Dem")
        .def(py::init<>())
        .def("input", &gen_impl::Dem::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("par_w"), py::arg("par_r"),
             py::arg("k_n"), py::arg("gamma_n"), py::arg("gamma_t"), py::arg("mu"),
             py::arg("density"), py::arg("gravity"), py::arg("dt"),
             "Input the grain positions, velocities, angular velocities and "
             "radii and the scalar parameters, copy the arrays to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &gen_impl::Dem::exec,
             "Run one full DEM step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::Dem::output,
             py::arg("o_p"), py::arg("o_v"), py::arg("o_w"),
             "Output the stepped position, velocity and angular velocity back "
             "into three numpy arrays, each of shape (3, num_particles).");
}
