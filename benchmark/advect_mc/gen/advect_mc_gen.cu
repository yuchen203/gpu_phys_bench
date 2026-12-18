#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // MacCormack advection of a MAC velocity field by itself: a semi-Lagrangian
    // step, a second one run backwards to measure what the first lost, a
    // correction built from the difference, and a limiter that discards the
    // correction where it would invent a value the first interpolation never
    // read. The two traces, the correction and the limiter are all specified in
    // the task description, and the array formats in its section 2; this block
    // only says what the scheme keeps in scratch.
    //
    // The middle field the scheme needs -- the result of the first step, which
    // the second step reads as a field -- is not part of the interface. Allocate
    // it, and anything else the implementation wants, inside this class: the
    // caller supplies three inputs and three outputs and nothing else. It also
    // means the two steps cannot be fused: the second reads the first's result
    // at a traced position, so every sample of it has to exist first.
    class AdvectMc
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields, keep the timestep dt and the physical y-length len_y
        // (ds = len_y/res_y), copy each field into a device buffer of the same
        // layout, allocate a device buffer for each output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float dt,
                   float len_y)
        {
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bx.ndim != 3 || bx.shape[0] < 2 || bx.shape[1] < 1 || bx.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            dt_ = dt;
            len_y_ = len_y;

            const size_t bytes_x = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t bytes_y = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t bytes_z = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_u_x_, bytes_x), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, bytes_y), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, bytes_z), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_x_, bytes_x), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, bytes_y), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, bytes_z), "cudaMalloc o_z");
            ck(cudaMemcpy(d_u_x_, bx.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D u_z");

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
        // arrays (same staggered shapes as the inputs).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_y,
                    py::array_t<float, py::array::c_style> o_z)
        {
            auto bx = o_x.request(), by = o_y.request(), bz = o_z.request();
            if (bx.ndim != 3 || bx.shape[0] != res_x_ + 1 || bx.shape[1] != res_y_ ||
                bx.shape[2] != res_z_)
                throw std::runtime_error("o_x must have shape (res_x+1, res_y, res_z)");
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("o_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("o_z must have shape (res_x, res_y, res_z+1)");
            const size_t bytes_x = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t bytes_y = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t bytes_z = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMemcpy(bx.ptr, d_o_x_, bytes_x, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(by.ptr, d_o_y_, bytes_y, cudaMemcpyDeviceToHost), "D2H o_y");
            ck(cudaMemcpy(bz.ptr, d_o_z_, bytes_z, cudaMemcpyDeviceToHost), "D2H o_z");
        }

        ~AdvectMc()
        {
            release();
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float dt_ = 0.0f, len_y_ = 0.0f;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // row-major, shapes (res_x+1, res_y, res_z), (res_x, res_y+1, res_z)
        // and (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, the same shapes as u_x, u_y and u_z. compute() writes the
        // result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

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
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work, including the pass that produces the
        // intermediate field, happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(advect_mc_gen, m)
{
    m.doc() = "pybind11 + CUDA: MacCormack semi-Lagrangian MAC-grid advection";

    py::class_<gen_impl::AdvectMc>(m, "AdvectMc")
        .def(py::init<>())
        .def("input", &gen_impl::AdvectMc::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("dt"), py::arg("len_y"),
             "Input the MAC velocity u_x, u_y, u_z fields and the scalars dt "
             "and len_y (ds = len_y / res_y), copy the arrays to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &gen_impl::AdvectMc::exec,
             "Run the MacCormack advection on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::AdvectMc::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the advected u_x, u_y, u_z fields back into numpy arrays.");
}
