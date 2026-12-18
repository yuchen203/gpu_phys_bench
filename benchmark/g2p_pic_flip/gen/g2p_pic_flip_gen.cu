#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Interpolates a MAC grid back onto particles with a linear kernel and
    // blends the PIC and FLIP updates -- the grid-to-particle half of a
    // PIC/FLIP step.
    //
    // --- input format ------------------------------------------------------
    // Both particle arrays are float32, C-contiguous and of shape
    // (3, num_particles), so a component runs contiguously over particles. Row
    // 0 is the x component, row 1 y, row 2 z. The particle count is inferred
    // from the shapes; the two arrays must agree.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //   par_u[c, n]  velocity of particle n along axis c, before the update
    //
    // The grid arrives twice, as it stood before the grid update and as it
    // stands after. Each is three float32 face-centered fields, which hold
    // their samples at different places:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes; the old and the new
    // grid must agree on it. The physical domain length len_y comes alongside
    // them, and the grid spacing follows as ds = len_y / res_y, with x and z
    // assumed to share that spacing, so dividing a position by ds puts it in
    // grid units. Apply a field's own offset to the grid-unit position before
    // computing the interpolation weights, so the 2x2x2 stencil is the one
    // surrounding the particle in that field's index space. Because the three
    // fields sample at different points, each velocity component is read from
    // its own set of nodes.
    //
    // alpha selects the blend between the two updates, 0 for pure PIC and 1
    // for pure FLIP. Writing interp(field) for the trilinear interpolation of a
    // field at the particle's position,
    //
    //   PIC:   v_new = interp(new_grid)
    //   FLIP:  v_new = v_old + interp(new_grid - old_grid)
    //
    // and the answer is (1 - alpha) * PIC + alpha * FLIP, with v_old the
    // particle's incoming velocity from par_u.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (3, num_particles) holding the updated
    // particle velocity, in the same component-major layout as par_u. Nothing
    // is written to disk: the caller supplies the destination array and
    // output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class G2pPicFlip
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> old_u_x,
                   py::array_t<float, py::array::c_style> old_u_y,
                   py::array_t<float, py::array::c_style> old_u_z,
                   py::array_t<float, py::array::c_style> new_u_x,
                   py::array_t<float, py::array::c_style> new_u_y,
                   py::array_t<float, py::array::c_style> new_u_z,
                   float alpha,
                   float len_y)
        {
            auto bp = par_p.request(), bu = par_u.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            auto box = old_u_x.request(), boy = old_u_y.request(), boz = old_u_z.request();
            auto bnx = new_u_x.request(), bny = new_u_y.request(), bnz = new_u_z.request();
            if (box.ndim != 3 || box.shape[0] < 2 || box.shape[1] < 1 || box.shape[2] < 1)
                throw std::runtime_error("old_u_x must have shape (res_x+1, res_y, res_z)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(box.shape[0]) - 1;
            res_y_ = static_cast<int>(box.shape[1]);
            res_z_ = static_cast<int>(box.shape[2]);
            auto check = [](const py::buffer_info &b, int nx, int ny, int nz, const char *msg)
            {
                if (b.ndim != 3 || b.shape[0] != nx || b.shape[1] != ny || b.shape[2] != nz)
                    throw std::runtime_error(msg);
            };
            check(boy, res_x_, res_y_ + 1, res_z_, "old_u_y must have shape (res_x, res_y+1, res_z)");
            check(boz, res_x_, res_y_, res_z_ + 1, "old_u_z must have shape (res_x, res_y, res_z+1)");
            check(bnx, res_x_ + 1, res_y_, res_z_, "new_u_x must have shape (res_x+1, res_y, res_z)");
            check(bny, res_x_, res_y_ + 1, res_z_, "new_u_y must have shape (res_x, res_y+1, res_z)");
            check(bnz, res_x_, res_y_, res_z_ + 1, "new_u_z must have shape (res_x, res_y, res_z+1)");
            alpha_ = alpha;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_old_u_x_, xbytes), "cudaMalloc old_u_x");
            ck(cudaMalloc(&d_old_u_y_, ybytes), "cudaMalloc old_u_y");
            ck(cudaMalloc(&d_old_u_z_, zbytes), "cudaMalloc old_u_z");
            ck(cudaMalloc(&d_new_u_x_, xbytes), "cudaMalloc new_u_x");
            ck(cudaMalloc(&d_new_u_y_, ybytes), "cudaMalloc new_u_y");
            ck(cudaMalloc(&d_new_u_z_, zbytes), "cudaMalloc new_u_z");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_old_u_x_, box.ptr, xbytes, cudaMemcpyHostToDevice), "H2D old_u_x");
            ck(cudaMemcpy(d_old_u_y_, boy.ptr, ybytes, cudaMemcpyHostToDevice), "H2D old_u_y");
            ck(cudaMemcpy(d_old_u_z_, boz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D old_u_z");
            ck(cudaMemcpy(d_new_u_x_, bnx.ptr, xbytes, cudaMemcpyHostToDevice), "H2D new_u_x");
            ck(cudaMemcpy(d_new_u_y_, bny.ptr, ybytes, cudaMemcpyHostToDevice), "H2D new_u_y");
            ck(cudaMemcpy(d_new_u_z_, bnz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D new_u_z");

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
        // array, of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_u)
        {
            auto bo = o_u.request();
            if (bo.ndim != 2 || bo.shape[0] != 3 || bo.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bo.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
        }

        ~G2pPicFlip()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_old_u_x_);
            cudaFree(d_old_u_y_);
            cudaFree(d_old_u_z_);
            cudaFree(d_new_u_x_);
            cudaFree(d_new_u_y_);
            cudaFree(d_new_u_z_);
            cudaFree(d_o_u_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float alpha_ = 0.0f, len_y_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Input device buffers, laid out exactly as the MAC grid arrays:
        // float32, row-major, d_old_u_x_ / d_new_u_x_ (res_x+1, res_y, res_z),
        // d_old_u_y_ / d_new_u_y_ (res_x, res_y+1, res_z), d_old_u_z_ /
        // d_new_u_z_ (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_old_u_x_ = nullptr;
        float *d_old_u_y_ = nullptr;
        float *d_old_u_z_ = nullptr;
        float *d_new_u_x_ = nullptr;
        float *d_new_u_y_ = nullptr;
        float *d_new_u_z_ = nullptr;

        // Output device buffer, laid out exactly as o_u: float32,
        // (3, num_particles), row-major. compute() writes the result here.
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

        // compute(): the whole transfer, run between exec()'s CUDA events.
        // Read the input device buffers, write the output device buffer. All
        // of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(g2p_pic_flip_gen, m)
{
    m.doc() = "pybind11 + CUDA: grid-to-particle transfer from a MAC grid";

    py::class_<gen_impl::G2pPicFlip>(m, "G2pPicFlip")
        .def(py::init<>())
        .def("input", &gen_impl::G2pPicFlip::input,
             py::arg("par_p"), py::arg("par_u"),
             py::arg("old_u_x"), py::arg("old_u_y"), py::arg("old_u_z"),
             py::arg("new_u_x"), py::arg("new_u_y"), py::arg("new_u_z"),
             py::arg("alpha"), py::arg("len_y"),
             "Input the particle positions par_p and pre-update velocities "
             "par_u, the MAC grids before and after the grid update, the "
             "PIC/FLIP blend alpha and len_y (ds = len_y / res_y), copy the "
             "arrays to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::G2pPicFlip::exec,
             "Run the grid-to-particle transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::G2pPicFlip::output,
             py::arg("o_u"),
             "Output the updated particle velocities back into a numpy array.");
}
