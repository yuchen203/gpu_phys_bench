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

    // One full Stable Fluids step on a MAC grid: a semi-Lagrangian self-
    // advection with an RK2 backtrace, an implicit viscosity solve, and a
    // pressure projection, in that order, inside a closed box. The three
    // stages, the traces, the two linear systems -- both cut around a solid
    // obstacle, with a weight per coupling -- and how a wall enters each of them
    // are all specified in the task description; this block only pins the array
    // formats.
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
    // its position in the array's index space, and interpolate there, both when
    // tracing and when sampling the component being advected.
    //
    // The offsets also say which of a component's walls is which in the
    // viscosity stage. A zero in an offset means that component's nodes sit *on*
    // the two walls perpendicular to that axis; a half means they sit half a
    // cell inside them.
    //
    // Twelve more float32 arrays come alongside, each holding the fraction of a
    // face open to fluid. Three are the pressure system's, on the MAC faces, and
    // share the shapes above. Nine are the viscosity systems', on the faces of
    // the dual box centred on a velocity node, MAC-shaped on that component's
    // unknown grid -- the field less the two planes it is normal to:
    //
    //   c_x, c_y, c_z     the shapes of u_x, u_y, u_z
    //   v_xx, v_xy, v_xz  (res_x, res_y, res_z) (res_x-1, res_y+1, res_z)
    //                     (res_x-1, res_y, res_z+1)
    //   v_yx, v_yy, v_yz  (res_x+1, res_y-1, res_z) (res_x, res_y, res_z)
    //                     (res_x, res_y-1, res_z+1)
    //   v_zx, v_zy, v_zz  (res_x+1, res_y, res_z-1) (res_x, res_y+1, res_z-1)
    //                     (res_x, res_y, res_z)
    //
    // They are fixed for the whole step: the solid does not move.
    //
    // The physical domain length len_y comes alongside, and the grid spacing
    // follows as ds = len_y / res_y, with x and z assumed to share it. A trace
    // runs in grid units, so a velocity displaces a point by dt times itself
    // over ds. nu is the kinematic viscosity, dt the timestep, and tol the
    // relative residual both the viscosity systems and the pressure system are
    // solved to.
    //
    // Nothing beyond these fifteen arrays and four scalars is part of the
    // interface. The field each stage hands the next, the iterates of the two
    // solves, the pressure and whatever a preconditioner wants are yours to
    // allocate, as is the choice of solver for each of the two -- they are
    // different operators and nothing requires the same one. The systems
    // themselves and the tolerance are not yours to choose.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays with the same staggered shapes as the inputs,
    // holding the field the step leaves. Nothing is written to disk: the caller
    // supplies the destination arrays and output() fills them.
    class StableFluids
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields and the twelve weight fields, keep the kinematic viscosity nu,
        // the timestep dt, the physical y-length len_y (ds = len_y/res_y) and
        // the tolerance tol, copy each array into a device buffer of the same
        // layout, allocate a device buffer for each output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   py::array_t<float, py::array::c_style> c_x,
                   py::array_t<float, py::array::c_style> c_y,
                   py::array_t<float, py::array::c_style> c_z,
                   py::array_t<float, py::array::c_style> v_xx,
                   py::array_t<float, py::array::c_style> v_xy,
                   py::array_t<float, py::array::c_style> v_xz,
                   py::array_t<float, py::array::c_style> v_yx,
                   py::array_t<float, py::array::c_style> v_yy,
                   py::array_t<float, py::array::c_style> v_yz,
                   py::array_t<float, py::array::c_style> v_zx,
                   py::array_t<float, py::array::c_style> v_zy,
                   py::array_t<float, py::array::c_style> v_zz,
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
            check(c_x, rx + 1, ry, rz, "c_x", "(res_x+1, res_y, res_z)");
            check(c_y, rx, ry + 1, rz, "c_y", "(res_x, res_y+1, res_z)");
            check(c_z, rx, ry, rz + 1, "c_z", "(res_x, res_y, res_z+1)");
            check(v_xx, rx, ry, rz, "v_xx", "(res_x, res_y, res_z)");
            check(v_xy, rx - 1, ry + 1, rz, "v_xy", "(res_x-1, res_y+1, res_z)");
            check(v_xz, rx - 1, ry, rz + 1, "v_xz", "(res_x-1, res_y, res_z+1)");
            check(v_yx, rx + 1, ry - 1, rz, "v_yx", "(res_x+1, res_y-1, res_z)");
            check(v_yy, rx, ry, rz, "v_yy", "(res_x, res_y, res_z)");
            check(v_yz, rx, ry - 1, rz + 1, "v_yz", "(res_x, res_y-1, res_z+1)");
            check(v_zx, rx + 1, ry, rz - 1, "v_zx", "(res_x+1, res_y, res_z-1)");
            check(v_zy, rx, ry + 1, rz - 1, "v_zy", "(res_x, res_y+1, res_z-1)");
            check(v_zz, rx, ry, rz, "v_zz", "(res_x, res_y, res_z)");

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
            upload(c_x, &d_c_x_, "c_x");
            upload(c_y, &d_c_y_, "c_y");
            upload(c_z, &d_c_z_, "c_z");
            upload(v_xx, &d_v_xx_, "v_xx");
            upload(v_xy, &d_v_xy_, "v_xy");
            upload(v_xz, &d_v_xz_, "v_xz");
            upload(v_yx, &d_v_yx_, "v_yx");
            upload(v_yy, &d_v_yy_, "v_yy");
            upload(v_yz, &d_v_yz_, "v_yz");
            upload(v_zx, &d_v_zx_, "v_zx");
            upload(v_zy, &d_v_zy_, "v_zy");
            upload(v_zz, &d_v_zz_, "v_zz");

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

        ~StableFluids()
        {
            release();
            for (float *p : {d_u_x_, d_u_y_, d_u_z_, d_c_x_, d_c_y_, d_c_z_,
                             d_v_xx_, d_v_xy_, d_v_xz_, d_v_yx_, d_v_yy_, d_v_yz_,
                             d_v_zx_, d_v_zy_, d_v_zz_, d_o_x_, d_o_y_, d_o_z_})
                cudaFree(p);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float nu_ = 0.0f, dt_ = 0.0f, len_y_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, each laid out exactly as the array of the same
        // name: float32, row-major, in the shapes listed above. compute() may
        // overwrite them.
        //   velocity:         d_u_x_, d_u_y_, d_u_z_
        //   pressure weights: d_c_x_, d_c_y_, d_c_z_ (the shapes of u_x, u_y, u_z)
        //   viscosity weights of u_x, u_y and u_z: d_v_xx_ .. d_v_zz_
        float *d_u_x_ = nullptr, *d_u_y_ = nullptr, *d_u_z_ = nullptr;
        float *d_c_x_ = nullptr, *d_c_y_ = nullptr, *d_c_z_ = nullptr;
        float *d_v_xx_ = nullptr, *d_v_xy_ = nullptr, *d_v_xz_ = nullptr;
        float *d_v_yx_ = nullptr, *d_v_yy_ = nullptr, *d_v_yz_ = nullptr;
        float *d_v_zx_ = nullptr, *d_v_zy_ = nullptr, *d_v_zz_ = nullptr;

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
        // the algorithm's work happens here, on every call: the advection, the
        // no-flux condition re-imposed after it, the three viscosity systems,
        // the no-flux condition re-imposed after those, the pressure solve and
        // the velocity correction.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(stable_fluids_gen, m)
{
    m.doc() = "pybind11 + CUDA: one Stable Fluids step on a MAC grid";

    py::class_<gen_impl::StableFluids>(m, "StableFluids")
        .def(py::init<>())
        .def("input", &gen_impl::StableFluids::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("c_x"), py::arg("c_y"), py::arg("c_z"),
             py::arg("v_xx"), py::arg("v_xy"), py::arg("v_xz"),
             py::arg("v_yx"), py::arg("v_yy"), py::arg("v_yz"),
             py::arg("v_zx"), py::arg("v_zy"), py::arg("v_zz"),
             py::arg("nu"), py::arg("dt"), py::arg("len_y"), py::arg("tol"),
             "Input the three MAC velocity fields, the three cell-face weights"
             " the pressure system is built from and the nine dual-face "
             "weights the three viscosity systems are, and the kinematic "
             "viscosity nu, the timestep dt, len_y (ds = len_y / res_y) and "
             "the tolerance tol, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &gen_impl::StableFluids::exec,
             "Run one Stable Fluids step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::StableFluids::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the stepped velocity fields back into numpy arrays.");
}
