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

    // An implicit viscosity solve on a MAC grid: backward-Euler diffusion of
    // each velocity component over one timestep, inside a closed box with solid
    // walls. The three components diffuse independently, so this is three
    // symmetric positive definite systems rather than one coupled system. The
    // equation, the coefficient alpha = nu * dt / ds^2, how a solid wall enters
    // each component's rows, and the tolerance are all specified in the task
    // description; this block only pins the array formats.
    //
    // --- input format ------------------------------------------------------
    // The three velocity fields are float32, C-contiguous, and staggered:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes; the three must agree on
    // it. A field is the right-hand side of its own system as well as the shape
    // of its solution.
    //
    // The offsets say which of a component's boundaries is which. A zero in an
    // offset means that component's nodes sit *on* the two walls perpendicular
    // to that axis; a half means they sit half a cell inside them.
    //
    // Nine more float32 arrays come alongside: the cut-cell weights, each the
    // fraction of a dual face open to fluid, three per component. They are
    // laid out MAC-wise on that component's unknown grid -- the field less the
    // two planes it is normal to -- so an entry along an axis is the dual face
    // below that node:
    //
    //   w_x_x, w_x_y, w_x_z  (res_x, res_y, res_z) (res_x-1, res_y+1, res_z)
    //                        (res_x-1, res_y, res_z+1)
    //   w_y_x, w_y_y, w_y_z  (res_x+1, res_y-1, res_z) (res_x, res_y, res_z)
    //                        (res_x, res_y-1, res_z+1)
    //   w_z_x, w_z_y, w_z_z  (res_x+1, res_y, res_z-1) (res_x, res_y+1, res_z-1)
    //                        (res_x, res_y, res_z)
    //
    // They are constant over the solve.
    //
    // The physical domain length len_y comes alongside, and the grid spacing
    // follows as ds = len_y / res_y, with x and z assumed to share it. nu is the
    // kinematic viscosity, dt the timestep, and tol the relative residual each
    // of the three systems is solved to.
    //
    // Nothing beyond these twelve arrays and four scalars is part of the
    // interface. The iterates, the residuals and whatever a preconditioner
    // wants are yours to allocate, as is the choice of solver and of how the
    // system is stored; the system itself and the tolerance are not.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays with the same staggered shapes as the inputs,
    // holding the diffused field. Nothing is written to disk: the caller
    // supplies the destination arrays and output() fills them.
    class ViscosityImplicit
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the shapes of the three MAC velocity fields and
        // the nine cut-cell weight arrays -- three per component, MAC-laid-out
        // on that component's unknown grid, so w_x_x is one longer along x than
        // u_x's unknowns are and so on -- keep the kinematic viscosity nu, the
        // timestep dt, the physical y-length len_y (ds = len_y/res_y) and the
        // tolerance tol, copy each array into a device buffer of the same
        // layout, allocate a device buffer for each output, then call
        // allocate(). The weights are constant over the solve.
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   py::array_t<float, py::array::c_style> w_x_x,
                   py::array_t<float, py::array::c_style> w_x_y,
                   py::array_t<float, py::array::c_style> w_x_z,
                   py::array_t<float, py::array::c_style> w_y_x,
                   py::array_t<float, py::array::c_style> w_y_y,
                   py::array_t<float, py::array::c_style> w_y_z,
                   py::array_t<float, py::array::c_style> w_z_x,
                   py::array_t<float, py::array::c_style> w_z_y,
                   py::array_t<float, py::array::c_style> w_z_z,
                   float nu,
                   float dt,
                   float len_y,
                   float tol)
        {
            auto bx = u_x.request();
            if (bx.ndim != 3 || bx.shape[0] < 3 || bx.shape[1] < 2 || bx.shape[2] < 2)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z) "
                                         "with every resolution greater than one");
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            nu_ = nu;
            dt_ = dt;
            len_y_ = len_y;
            tol_ = tol;

            const int rx = res_x_, ry = res_y_, rz = res_z_;
            // Checks one array's shape.
            auto check = [](py::array_t<float, py::array::c_style> &a,
                            int d0, int d1, int d2, const char *name, const char *shape)
            {
                if (a.ndim() != 3 || a.shape(0) != d0 || a.shape(1) != d1 || a.shape(2) != d2)
                    throw std::runtime_error(std::string(name) + " must have shape " + shape);
            };
            check(u_y, rx, ry + 1, rz, "u_y", "(res_x, res_y+1, res_z)");
            check(u_z, rx, ry, rz + 1, "u_z", "(res_x, res_y, res_z+1)");
            check(w_x_x, rx, ry, rz, "w_x_x", "(res_x, res_y, res_z)");
            check(w_x_y, rx - 1, ry + 1, rz, "w_x_y", "(res_x-1, res_y+1, res_z)");
            check(w_x_z, rx - 1, ry, rz + 1, "w_x_z", "(res_x-1, res_y, res_z+1)");
            check(w_y_x, rx + 1, ry - 1, rz, "w_y_x", "(res_x+1, res_y-1, res_z)");
            check(w_y_y, rx, ry, rz, "w_y_y", "(res_x, res_y, res_z)");
            check(w_y_z, rx, ry - 1, rz + 1, "w_y_z", "(res_x, res_y-1, res_z+1)");
            check(w_z_x, rx + 1, ry, rz - 1, "w_z_x", "(res_x+1, res_y, res_z-1)");
            check(w_z_y, rx, ry + 1, rz - 1, "w_z_y", "(res_x, res_y+1, res_z-1)");
            check(w_z_z, rx, ry, rz, "w_z_z", "(res_x, res_y, res_z)");

            // Allocates an array's device buffer and copies it there.
            auto upload = [](py::array_t<float, py::array::c_style> &a, float **dst,
                             const char *name)
            {
                const size_t bytes = sizeof(float) * a.size();
                ck(cudaMalloc(dst, bytes), (std::string("cudaMalloc ") + name).c_str());
                ck(cudaMemcpy(*dst, a.data(), bytes, cudaMemcpyHostToDevice),
                   (std::string("H2D ") + name).c_str());
            };
            upload(u_x, &d_u_x_, "u_x");
            upload(u_y, &d_u_y_, "u_y");
            upload(u_z, &d_u_z_, "u_z");
            upload(w_x_x, &d_w_x_x_, "w_x_x");
            upload(w_x_y, &d_w_x_y_, "w_x_y");
            upload(w_x_z, &d_w_x_z_, "w_x_z");
            upload(w_y_x, &d_w_y_x_, "w_y_x");
            upload(w_y_y, &d_w_y_y_, "w_y_y");
            upload(w_y_z, &d_w_y_z_, "w_y_z");
            upload(w_z_x, &d_w_z_x_, "w_z_x");
            upload(w_z_y, &d_w_z_y_, "w_z_y");
            upload(w_z_z, &d_w_z_z_, "w_z_z");

            ck(cudaMalloc(&d_o_x_, sizeof(float) * (rx + 1) * ry * rz), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, sizeof(float) * rx * (ry + 1) * rz), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, sizeof(float) * rx * ry * (rz + 1)), "cudaMalloc o_z");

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

        ~ViscosityImplicit()
        {
            release();
            for (float *p : {d_u_x_, d_u_y_, d_u_z_,
                             d_w_x_x_, d_w_x_y_, d_w_x_z_, d_w_y_x_, d_w_y_y_, d_w_y_z_,
                             d_w_z_x_, d_w_z_y_, d_w_z_z_, d_o_x_, d_o_y_, d_o_z_})
                cudaFree(p);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float nu_ = 0.0f, dt_ = 0.0f, len_y_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, each laid out exactly as the array of the same
        // name: float32, row-major. compute() may overwrite them.
        //   velocity: d_u_x_, d_u_y_, d_u_z_ in the shapes listed above
        //   weights of u_x: d_w_x_x_ (res_x, res_y, res_z),
        //                   d_w_x_y_ (res_x-1, res_y+1, res_z),
        //                   d_w_x_z_ (res_x-1, res_y, res_z+1)
        //   weights of u_y: d_w_y_x_ (res_x+1, res_y-1, res_z),
        //                   d_w_y_y_ (res_x, res_y, res_z),
        //                   d_w_y_z_ (res_x, res_y-1, res_z+1)
        //   weights of u_z: d_w_z_x_ (res_x+1, res_y, res_z-1),
        //                   d_w_z_y_ (res_x, res_y+1, res_z-1),
        //                   d_w_z_z_ (res_x, res_y, res_z)
        float *d_u_x_ = nullptr, *d_u_y_ = nullptr, *d_u_z_ = nullptr;
        float *d_w_x_x_ = nullptr, *d_w_x_y_ = nullptr, *d_w_x_z_ = nullptr;
        float *d_w_y_x_ = nullptr, *d_w_y_y_ = nullptr, *d_w_y_z_ = nullptr;
        float *d_w_z_x_ = nullptr, *d_w_z_y_ = nullptr, *d_w_z_z_ = nullptr;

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
        // the algorithm's work happens here, on every call: all three systems
        // and anything they need set up first.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(viscosity_implicit_gen, m)
{
    m.doc() = "pybind11 + CUDA: implicit viscosity on a MAC grid";

    py::class_<gen_impl::ViscosityImplicit>(m, "ViscosityImplicit")
        .def(py::init<>())
        .def("input", &gen_impl::ViscosityImplicit::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("w_x_x"), py::arg("w_x_y"), py::arg("w_x_z"),
             py::arg("w_y_x"), py::arg("w_y_y"), py::arg("w_y_z"),
             py::arg("w_z_x"), py::arg("w_z_y"), py::arg("w_z_z"),
             py::arg("nu"), py::arg("dt"), py::arg("len_y"), py::arg("tol"),
             "Input the three MAC velocity fields, the nine cut-cell weight "
             "arrays and the kinematic viscosity nu, the timestep dt, len_y "
             "(ds = len_y / res_y) and the tolerance tol, copy the arrays to "
             "the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::ViscosityImplicit::exec,
             "Run the implicit viscosity solve on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::ViscosityImplicit::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the diffused velocity fields back into numpy arrays.");
}
