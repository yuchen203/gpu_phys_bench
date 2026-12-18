#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Interpolates a MAC grid back onto particles with a linear kernel -- the
    // grid-to-particle half of an APIC step. A particle takes its velocity off
    // the grid in the ordinary way and, alongside it, the affine state B: the
    // same weighted sum, weighted again by where each node sits relative to the
    // particle. There is no blend and no second grid; the affine state is what
    // carries the detail a plain PIC transfer loses.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32, C-contiguous and of shape (3, num_particles), so a
    // component runs contiguously over particles. Row 0 is the x component,
    // row 1 y, row 2 z. The particle count is inferred from its shape.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //
    // The grid is three float32 face-centered fields, which hold their samples
    // at different places:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes. The physical domain
    // length len_y comes alongside them, and the grid spacing follows as
    // ds = len_y / res_y, with x and z assumed to share that spacing, so
    // dividing a position by ds puts it in grid units. Apply a field's own
    // offset to the grid-unit position before computing the interpolation
    // weights, so the 2x2x2 stencil is the one surrounding the particle in that
    // field's index space.
    //
    // --- the transfer ------------------------------------------------------
    // Over each field's own stencil,
    //
    //     v_p^r    = sum of  w * v_node^r
    //     B[r][d]  = sum of  w * v_node^r * ( x_node - x_p )_d
    //
    // with the displacement running from the particle to the node, in physical
    // units. Node (i, j, k) of u_x sits at ds * (i, j + 0.5, k + 0.5), and
    // likewise for the other two fields with their own offsets.
    //
    // Because the three components come from three different fields, row r of B
    // is built entirely from field r -- its weights, its node velocities and the
    // displacements to its nodes. One particle uses three stencils and three
    // sets of displacements, one per row, and no part of row r touches any other
    // field.
    //
    // --- output format -----------------------------------------------------
    // Two float32 arrays: o_u of shape (3, num_particles) holding the
    // interpolated velocity in the same component-major layout as par_p, and
    // o_b of shape (3, 3, num_particles) holding the affine state, o_b[r, d, n]
    // being row r and column d of particle n's matrix. Nothing is written to
    // disk: the caller supplies the destination arrays and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class G2pApic
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y)
        {
            auto bp = par_p.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bx.ndim != 3 || bx.shape[0] < 2 || bx.shape[1] < 1 || bx.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_u_x_, xbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, ybytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, zbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_b_, 3 * pbytes), "cudaMalloc o_b");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_u_x_, bx.ptr, xbytes, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, ybytes, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D u_z");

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
        // arrays, of shape (3, num_particles) and (3, 3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_b)
        {
            auto bu = o_u.request(), bb = o_b.request();
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bb.ndim != 3 || bb.shape[0] != 3 || bb.shape[1] != 3 ||
                bb.shape[2] != num_particles_)
                throw std::runtime_error("o_b must have shape (3, 3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bu.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bb.ptr, d_o_b_, 3 * bytes, cudaMemcpyDeviceToHost), "D2H o_b");
        }

        ~G2pApic()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_u_);
            cudaFree(d_o_b_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // row-major, (res_x+1, res_y, res_z), (res_x, res_y+1, res_z) and
        // (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffers, laid out exactly as o_u and o_b: float32,
        // (3, num_particles) and (3, 3, num_particles), row-major. compute()
        // writes the result here.
        float *d_o_u_ = nullptr;
        float *d_o_b_ = nullptr;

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

PYBIND11_MODULE(g2p_apic_gen, m)
{
    m.doc() = "pybind11 + CUDA: APIC grid-to-particle transfer from a MAC grid";

    py::class_<gen_impl::G2pApic>(m, "G2pApic")
        .def(py::init<>())
        .def("input", &gen_impl::G2pApic::input,
             py::arg("par_p"), py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"),
             "Input the particle positions par_p and the MAC velocity fields "
             "u_x, u_y, u_z and len_y (ds = len_y / res_y), copy the arrays to"
             " the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::G2pApic::exec,
             "Run the grid-to-particle transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::G2pApic::output,
             py::arg("o_u"), py::arg("o_b"),
             "Output the interpolated particle velocity and the affine state "
             "back into numpy arrays.");
}
