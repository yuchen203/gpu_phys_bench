#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Transfers particle mass and momentum onto a MAC grid with a linear kernel,
    // then converts the accumulated momentum to velocity -- the particle-to-grid
    // half of an APIC step. What makes it APIC rather than PIC is that a
    // particle carries an affine matrix as well as a velocity, and contributes
    // to a node the velocity that affine field predicts there rather than its
    // own.
    //
    // --- input format ------------------------------------------------------
    // The particle arrays are float32 and C-contiguous. par_p and par_u have
    // shape (3, num_particles), so a component runs contiguously over
    // particles; row 0 is the x component, row 1 y, row 2 z. par_c has shape
    // (3, 3, num_particles), so each of the nine matrix entries likewise runs
    // contiguously over particles. The particle count is inferred from the
    // shapes; the three arrays must agree.
    //
    //   par_p[c, n]     position of particle n along axis c, in physical units
    //   par_u[c, n]     velocity of particle n along axis c
    //   par_c[r, c, n]  row r, column c of particle n's affine matrix
    //
    // The cell resolution (res_x, res_y, res_z) and the physical domain length
    // len_y come alongside them. The grid spacing follows as ds = len_y / res_y,
    // with x and z assumed to share that spacing, so dividing a position by ds
    // puts it in grid units.
    //
    // The three face-centered fields hold their samples at different places:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // Apply a field's own offset to the grid-unit position before computing the
    // trilinear weights, so the 2x2x2 stencil is the one surrounding the
    // particle in that field's index space. Because the three fields sample at
    // different points, each one accumulates its own mass and momentum.
    //
    // --- the transfer ------------------------------------------------------
    // Every particle carries the same mass, so a node's mass receives the
    // trilinear weight; the common factor cancels in the division below, which
    // is why no per-particle mass is passed in. Its momentum receives that
    // weight times
    //
    //     par_u[c, n]  +  ( row c of C ) . ( x_i - x_p )
    //
    // with x_i the physical position of the node being written and x_p the
    // particle's, the displacement running from the particle to the node. Node
    // (i, j, k) of u_x sits at ds * (i, j + 0.5, k + 0.5), and likewise for the
    // other two fields with their own offsets -- so one particle sees three
    // different displacements, and only one row of C is wanted per component.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays of the staggered shapes above, holding the grid
    // velocity: at every node the accumulated momentum divided by the
    // accumulated mass, and zero at any node whose accumulated mass is zero.
    // Nothing is written to disk: the caller supplies the destination arrays
    // and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class P2gApic
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> par_c,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y)
        {
            auto bp = par_p.request(), bu = par_u.request(), bc = par_c.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            if (bc.ndim != 3 || bc.shape[0] != 3 || bc.shape[1] != 3 || bc.shape[2] != bp.shape[1])
                throw std::runtime_error("par_c must have shape (3, 3, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_c_, 3 * pbytes), "cudaMalloc par_c");
            ck(cudaMalloc(&d_o_x_, xbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, ybytes), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, zbytes), "cudaMalloc o_z");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_par_c_, bc.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_c");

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
        // arrays, of the staggered shapes above.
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
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMemcpy(bx.ptr, d_o_x_, xbytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(by.ptr, d_o_y_, ybytes, cudaMemcpyDeviceToHost), "D2H o_y");
            ck(cudaMemcpy(bz.ptr, d_o_z_, zbytes, cudaMemcpyDeviceToHost), "D2H o_z");
        }

        ~P2gApic()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_c_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Input device buffer, laid out exactly as par_c: float32,
        // (3, 3, num_particles), row-major. compute() may overwrite it.
        float *d_par_c_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, (res_x+1, res_y, res_z), (res_x, res_y+1, res_z) and
        // (res_x, res_y, res_z+1). compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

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
        // Read the input device buffers, write the output device buffers. All
        // of the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(p2g_apic_gen, m)
{
    m.doc() = "pybind11 + CUDA: APIC particle-to-grid transfer onto a MAC grid";

    py::class_<gen_impl::P2gApic>(m, "P2gApic")
        .def(py::init<>())
        .def("input", &gen_impl::P2gApic::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_c"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"),
             "Input the particle positions par_p, velocities par_u and affine "
             "matrices par_c, the cell resolution and len_y (ds = len_y / "
             "res_y), copy the arrays to the device, keep the scalars, and "
             "allocate.")
        .def("exec", &gen_impl::P2gApic::exec,
             "Run the particle-to-grid transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::P2gApic::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the grid velocity u_x, u_y, u_z fields back into numpy "
             "arrays, zero where no mass was accumulated.");
}
