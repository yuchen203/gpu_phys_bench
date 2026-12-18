#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs the streaming step of a D3Q27 lattice Boltzmann solver: every
    // distribution is carried from the cell it is in to the neighbouring cell
    // its lattice direction points at, with the grid periodic in all three
    // axes. The lattice and the shift are specified in the task description;
    // this block only pins the array formats. Nothing constrains how the grid
    // is stored internally.
    //
    // The step moves values and does no arithmetic on them: every number in
    // the output is a number from the input, in a different place.
    //
    // --- input format ------------------------------------------------------
    // par_f is float32 and C-contiguous, so z is the fastest-varying axis:
    //
    //   par_f[i, x, y, z]  shape (27, res_x, res_y, res_z): the distribution
    //                      of the cell at grid coordinates (x, y, z) along
    //                      lattice direction i, numbered as in the task
    //                      description
    //
    // The grid resolution is inferred from that shape; the first axis is
    // always 27, and the three grid axes need not be equal. There are no
    // scalar parameters: streaming has none.
    //
    // --- output format -----------------------------------------------------
    // The streamed distributions, shape (27, res_x, res_y, res_z), indexed the
    // same way as the input. Nothing is written to disk: the caller supplies
    // the destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class StreamD3Q27
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, copy it into a device buffer of the
        // same layout, allocate a device buffer for the output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> par_f)
        {
            auto bf = par_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 27)
                throw std::runtime_error("par_f must have shape (27, res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bf.shape[1]);
            res_y_ = static_cast<int>(bf.shape[2]);
            res_z_ = static_cast<int>(bf.shape[3]);

            const size_t bytes = sizeof(float) * 27 * res_x_ * res_y_ * res_z_;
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
        // array of shape (27, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 27 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (27, res_x, res_y, res_z)");
            const size_t bytes = sizeof(float) * 27 * res_x_ * res_y_ * res_z_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~StreamD3Q27()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;

        // Input device buffer, laid out exactly as par_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // res_x_, res_y_ and res_z_. Allocation only: no kernel launches,
        // copies, memsets or other GPU work, no device, stream or kernel
        // configuration, no creation of streams, events, CUDA graphs or
        // library handles, and nothing that reads the input data. Size queries
        // that launch nothing and read-only property queries are fine. Storage
        // sized by the input data belongs in compute() (timed), or reserve a
        // bound here.
        void allocate() {}

        // compute(): the whole streaming step, run between exec()'s CUDA
        // events. Read the input device buffer, write the output device
        // buffer. All of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(stream_d3q27_gen, m)
{
    m.doc() = "pybind11 + CUDA: D3Q27 lattice Boltzmann streaming";

    py::class_<gen_impl::StreamD3Q27>(m, "StreamD3Q27")
        .def(py::init<>())
        .def("input", &gen_impl::StreamD3Q27::input,
             py::arg("par_f"),
             "Input the distribution functions par_f, copy the array to the "
             "device and allocate.")
        .def("exec", &gen_impl::StreamD3Q27::exec,
             "Run the streaming step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::StreamD3Q27::output,
             py::arg("o_f"),
             "Output the streamed distributions back into a numpy array.");
}
