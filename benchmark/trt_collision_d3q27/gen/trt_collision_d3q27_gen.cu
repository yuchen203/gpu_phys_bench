#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs the two-relaxation-time collision step of a D3Q27 lattice
    // Boltzmann solver: every cell's distributions are relaxed toward local
    // equilibrium, with the symmetric and antisymmetric parts relaxed at two
    // different rates. The lattice, the equilibrium and the collision are
    // specified in the task description; this block only pins the array
    // formats. Nothing constrains how the cells are stored internally.
    //
    // Collision is entirely local: a cell is relaxed from the twenty-seven
    // numbers it holds, and never reads another cell.
    //
    // --- input format ------------------------------------------------------
    // par_f is float32 and C-contiguous, so a row runs contiguously over
    // cells:
    //
    //   par_f[i, n]  shape (27, num_cells): the distribution function of cell
    //                n along lattice direction i, numbered as in the task
    //                description
    //
    // The cell count is inferred from that shape; the first axis is always 27.
    // The scalars are the two relaxation rates omega_plus and omega_minus.
    //
    // --- output format -----------------------------------------------------
    // The post-collision distributions, shape (27, num_cells), row i holding
    // direction i and cells in the same order as the input. Nothing is written
    // to disk: the caller supplies the destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class TrtCollisionD3Q27
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the array into
        // a device buffer of the same layout, allocate a device buffer for the
        // output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_f,
                   float omega_plus,
                   float omega_minus)
        {
            auto bf = par_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 27)
                throw std::runtime_error("par_f must have shape (27, num_cells)");
            num_cells_ = static_cast<int>(bf.shape[1]);
            omega_plus_ = omega_plus;
            omega_minus_ = omega_minus;

            const size_t bytes = sizeof(float) * 27 * num_cells_;
            ck(cudaMalloc(&d_par_f_, bytes), "cudaMalloc par_f");
            ck(cudaMalloc(&d_o_f_, bytes), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_f_, bf.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_f");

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
        // array of shape (27, num_cells).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 27 || bf.shape[1] != num_cells_)
                throw std::runtime_error("o_f must have shape (27, num_cells)");
            const size_t bytes = sizeof(float) * 27 * num_cells_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~TrtCollisionD3Q27()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_cells_ = 0;
        float omega_plus_ = 0.0f, omega_minus_ = 0.0f;

        // Input device buffer, laid out exactly as par_f: float32,
        // (27, num_cells), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (27, num_cells), row-major. compute() writes the result here.
        float *d_o_f_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_cells_ and the scalar parameters. Allocation only: no kernel
        // launches, copies, memsets or other GPU work, no device, stream or
        // kernel configuration, no creation of streams, events, CUDA graphs or
        // library handles, and nothing that reads the input data. Size queries
        // that launch nothing and read-only property queries are fine. Storage
        // sized by the input data belongs in compute() (timed), or reserve a
        // bound here.
        void allocate() {}

        // compute(): the whole collision step, run between exec()'s CUDA
        // events. Read the input device buffer, write the output device
        // buffer. All of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(trt_collision_d3q27_gen, m)
{
    m.doc() = "pybind11 + CUDA: D3Q27 lattice Boltzmann TRT collision";

    py::class_<gen_impl::TrtCollisionD3Q27>(m, "TrtCollisionD3Q27")
        .def(py::init<>())
        .def("input", &gen_impl::TrtCollisionD3Q27::input,
             py::arg("par_f"), py::arg("omega_plus"), py::arg("omega_minus"),
             "Input the distribution functions par_f and the two relaxation "
             "rates omega_plus and omega_minus, copy the array to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &gen_impl::TrtCollisionD3Q27::exec,
             "Run the TRT collision on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::TrtCollisionD3Q27::output,
             py::arg("o_f"),
             "Output the post-collision distributions back into a numpy array.");
}
