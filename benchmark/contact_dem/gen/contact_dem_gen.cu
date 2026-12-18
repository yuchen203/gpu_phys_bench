#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Evaluates the normal contact force of a DEM sand simulator: for every
    // pair of overlapping grains, a linear spring in the overlap and a dashpot
    // in the approach speed, accumulated onto both grains with opposite signs.
    // The contact model, the sign conventions and the accumulation are
    // specified in the task description; this block pins the array formats
    // and summarises the contact. Nothing constrains how contacts are found,
    // or how the sums are organised.
    //
    // --- input format ------------------------------------------------------
    // Every array is float32 and C-contiguous:
    //
    //   par_p[c, i]  shape (3, num_particles): component c of grain i's
    //                position, c = 0, 1, 2 for x, y, z
    //   par_v[c, i]  shape (3, num_particles): component c of its velocity
    //   par_r[i]     shape (num_particles,): its radius
    //
    // The grain count is inferred from those shapes, which must agree. The
    // radii are not all equal, so the distance at which two grains touch is the
    // sum of their own two radii and not a single number. The scalars are the
    // spring constant k_n and the normal damping gamma_n.
    //
    // There are no angular velocities among the inputs. This task has no
    // tangential force, and the surface motion a spinning grain would add is
    // perpendicular to the contact normal, so it cannot enter the normal
    // approach speed.
    //
    // --- the contact -------------------------------------------------------
    // Writing x for position (par_p), for an ordered pair (i, j) with
    // d = x_i - x_j, dist = |d| and delta = r_i + r_j - dist, the pair is in
    // contact when delta > 0, and then
    //
    //   n    = d / dist
    //   v_n  = (v_i - v_j) . n
    //   fn   = max(k_n * delta - gamma_n * v_n, 0)
    //   F_ij = fn * n
    //
    // contributing +F_ij to grain i's force and -F_ij to grain j's. Each
    // contact (each unordered pair) counts once: F_ji = -F_ij, so (j, i) is
    // the same contact, not a second one. The forces sum to zero over the
    // whole system, and a contact whose fn clamps to zero contributes nothing
    // at all.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (3, num_particles), in the same grain order as
    // the input, holding the total normal contact force on each grain. A grain
    // touching nothing has zero force. Nothing is written to disk: the caller
    // supplies the destination array and output() fills it.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class ContactDem
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_r,
                   float k_n, float gamma_n)
        {
            auto bp = par_p.request(), bv = par_v.request(), br = par_r.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            if (br.ndim != 1 || br.shape[0] != bp.shape[1])
                throw std::runtime_error("par_r must have shape (num_particles,)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            k_n_ = k_n;
            gamma_n_ = gamma_n;

            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            const size_t bytes1 = sizeof(float) * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes3), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes3), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_r_, bytes1), "cudaMalloc par_r");
            ck(cudaMalloc(&d_o_f_, bytes3), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_v");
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

        // (3) output: copy the output device buffer into the provided numpy
        // array of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 3 || bf.shape[1] != num_particles_)
                throw std::runtime_error("o_f must have shape (3, num_particles)");
            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes3, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~ContactDem()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_par_r_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float k_n_ = 0.0f, gamma_n_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;

        // Input device buffer, laid out exactly as par_r: float32,
        // (num_particles,). compute() may overwrite it.
        float *d_par_r_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_f_ = nullptr;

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

        // compute(): the whole force evaluation, run between exec()'s CUDA
        // events. Read the input device buffers, write the output device
        // buffer. All of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(contact_dem_gen, m)
{
    m.doc() = "pybind11 + CUDA: the normal contact force of a DEM sand simulator";

    py::class_<gen_impl::ContactDem>(m, "ContactDem")
        .def(py::init<>())
        .def("input", &gen_impl::ContactDem::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("par_r"),
             py::arg("k_n"), py::arg("gamma_n"),
             "Input the grain positions, velocities and radii and the spring "
             "constant k_n and the normal damping gamma_n, copy the arrays to "
             "the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::ContactDem::exec,
             "Evaluate the normal contact force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &gen_impl::ContactDem::output,
             py::arg("o_f"),
             "Output the total normal contact force back into a numpy array of "
             "shape (3, num_particles).");
}
