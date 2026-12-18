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

    // One full step of an advection-reflection fluid solver on a MAC grid: a
    // half step of MacCormack advection, a pressure projection, a reflection
    // through it, a second half step transported by the projected field, and a
    // second projection. The five stages, which field each advection carries and
    // which one transports it, the MacCormack traces and their limiter, and the
    // pure Neumann system the projection solves -- cut around a solid obstacle,
    // with a weight per face -- are all specified in the task description; this
    // block only pins the array formats.
    //
    // --- input format ------------------------------------------------------
    // The three velocity fields are float32, C-contiguous, and staggered:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes; the three must agree on
    // it. Subtract a field's own offset from the grid-unit query point to get
    // its position in the array's index space, and interpolate there -- when
    // tracing, when sampling the field being advected, and when sampling the
    // intermediate a MacCormack pass leaves behind, which carries the offset of
    // the component it holds.
    //
    // Three more float32 arrays come alongside, with exactly those shapes, one
    // per face: the fraction of that face open to fluid. Zero on the six sides
    // of the box and on every face the solid covers, one on a face wholly in
    // fluid, and the fraction between on a face the surface crosses. They are
    // fixed for the whole step.
    //
    // The physical domain length len_y comes alongside, and the grid spacing
    // follows as ds = len_y / res_y, with x and z assumed to share it. A trace
    // runs in grid units, so a velocity displaces a point by dt times itself
    // over ds. dt is the timestep of the whole step -- each of the two
    // advections covers half of it -- and tol is the relative residual each of
    // the two pressure systems is solved to.
    //
    // None of the grid beyond these six fields is part of the interface. The
    // intermediate of a MacCormack pass, the fields the stages hand to each
    // other, the pressure and whatever the solver wants are all yours to
    // allocate. How the pressure system is stored and which solver reaches the
    // tolerance are yours to choose; the system itself and the tolerance are
    // not.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays with the same staggered shapes as the inputs,
    // holding the field the step leaves. Nothing is written to disk: the caller
    // supplies the destination arrays and output() fills them.
    class McR
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields and the three face-weight fields, keep the timestep dt, the
        // physical y-length len_y (ds = len_y/res_y) and the pressure tolerance
        // tol, copy each array into a device buffer of the same layout,
        // allocate a device buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   py::array_t<float, py::array::c_style> w_x,
                   py::array_t<float, py::array::c_style> w_y,
                   py::array_t<float, py::array::c_style> w_z,
                   float dt,
                   float len_y,
                   float tol)
        {
            auto bux = u_x.request(), buy = u_y.request(), buz = u_z.request();
            auto bwx = w_x.request(), bwy = w_y.request(), bwz = w_z.request();
            if (bux.ndim != 3 || bux.shape[0] < 2 || bux.shape[1] < 1 || bux.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            res_x_ = static_cast<int>(bux.shape[0]) - 1;
            res_y_ = static_cast<int>(bux.shape[1]);
            res_z_ = static_cast<int>(bux.shape[2]);
            auto same = [](const py::buffer_info &a, int d0, int d1, int d2)
            {
                return a.ndim == 3 && a.shape[0] == d0 && a.shape[1] == d1 && a.shape[2] == d2;
            };
            const int rx = res_x_, ry = res_y_, rz = res_z_;
            if (!same(buy, rx, ry + 1, rz))
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (!same(buz, rx, ry, rz + 1))
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            if (!same(bwx, rx + 1, ry, rz))
                throw std::runtime_error("w_x must have shape (res_x+1, res_y, res_z)");
            if (!same(bwy, rx, ry + 1, rz))
                throw std::runtime_error("w_y must have shape (res_x, res_y+1, res_z)");
            if (!same(bwz, rx, ry, rz + 1))
                throw std::runtime_error("w_z must have shape (res_x, res_y, res_z+1)");
            dt_ = dt;
            len_y_ = len_y;
            tol_ = tol;

            const size_t bytes_x = sizeof(float) * (rx + 1) * ry * rz;
            const size_t bytes_y = sizeof(float) * rx * (ry + 1) * rz;
            const size_t bytes_z = sizeof(float) * rx * ry * (rz + 1);
            ck(cudaMalloc(&d_u_x_, bytes_x), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, bytes_y), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, bytes_z), "cudaMalloc u_z");
            ck(cudaMalloc(&d_w_x_, bytes_x), "cudaMalloc w_x");
            ck(cudaMalloc(&d_w_y_, bytes_y), "cudaMalloc w_y");
            ck(cudaMalloc(&d_w_z_, bytes_z), "cudaMalloc w_z");
            ck(cudaMalloc(&d_o_x_, bytes_x), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, bytes_y), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, bytes_z), "cudaMalloc o_z");
            ck(cudaMemcpy(d_u_x_, bux.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, buy.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, buz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D u_z");
            ck(cudaMemcpy(d_w_x_, bwx.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D w_x");
            ck(cudaMemcpy(d_w_y_, bwy.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D w_y");
            ck(cudaMemcpy(d_w_z_, bwz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D w_z");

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

        ~McR()
        {
            release();
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_w_x_);
            cudaFree(d_w_y_);
            cudaFree(d_w_z_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float dt_ = 0.0f, len_y_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as u_x, u_y, u_z and w_x,
        // w_y, w_z: float32, row-major, shapes (res_x+1, res_y, res_z),
        // (res_x, res_y+1, res_z) and (res_x, res_y, res_z+1) for the x, y and
        // z faces. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;
        float *d_w_x_ = nullptr;
        float *d_w_y_ = nullptr;
        float *d_w_z_ = nullptr;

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
        // the algorithm's work happens here, on every call: both advections
        // including the intermediate pass each one needs, the no-flux
        // condition imposed after each of them, both pressure solves and their
        // corrections, and the reflection between them.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(mc_r_gen, m)
{
    m.doc() = "pybind11 + CUDA: one advection-reflection step on a MAC grid";

    py::class_<gen_impl::McR>(m, "McR")
        .def(py::init<>())
        .def("input", &gen_impl::McR::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("w_x"), py::arg("w_y"), py::arg("w_z"),
             py::arg("dt"), py::arg("len_y"), py::arg("tol"),
             "Input the three MAC velocity fields and the three face-weight "
             "fields (the fraction of each face open to fluid) and the "
             "timestep dt, len_y (ds = len_y / res_y) and the pressure "
             "tolerance tol, copy the arrays to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &gen_impl::McR::exec,
             "Run one advection-reflection step on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::McR::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the stepped velocity fields back into numpy arrays.");
}
