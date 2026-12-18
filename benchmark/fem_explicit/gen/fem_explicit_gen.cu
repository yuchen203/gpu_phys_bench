#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Runs one explicit integration step of a finite-element elastic solid:
    // each tetrahedron compares its current shape with its rest shape, the
    // stress that follows is turned into forces on its four vertices, and one
    // forward Euler step advances the vertices under them. The deformation
    // gradient, the constitutive model, the nodal forces, the lumped mass and
    // the integrator are specified in the task description; this block only
    // pins the array formats. Nothing constrains how the forces are gathered
    // onto the vertices, or how the mesh is stored internally.
    //
    // --- input format ------------------------------------------------------
    // All arrays are C-contiguous. The three vertex arrays share a layout, so
    // a row runs contiguously over vertices:
    //
    //   par_x[c, n]     shape (3, num_verts): current position of vertex n
    //                   along axis c (rows 0/1/2 = x/y/z)
    //   par_v[c, n]     shape (3, num_verts): its velocity
    //   par_rest[c, n]  shape (3, num_verts): its rest position, the
    //                   undeformed configuration the strain is measured from
    //
    // The mesh is an unordered list of tetrahedra:
    //
    //   tet[k, t]       shape (4, num_tets), int32: the four vertex indices of
    //                   tetrahedron t, rows 0/1/2/3 = i0/i1/i2/i3
    //
    // The vertex count is inferred from par_x, and the tetrahedron count from
    // tet. The scalars are the density rho, the Lame parameters mu and lam,
    // and the timestep dt.
    //
    // --- output format -----------------------------------------------------
    // The vertex positions o_x and velocities o_v after the step, each float32
    // of shape (3, num_verts), in the same vertex order as the input. Nothing is
    // written to disk: the caller supplies the destination arrays and output()
    // fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class FemExplicit
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_rest,
                   py::array_t<int, py::array::c_style> tet,
                   float rho,
                   float mu,
                   float lam,
                   float dt)
        {
            auto bx = par_x.request(), bv = par_v.request();
            auto br = par_rest.request(), bt = tet.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_verts)");
            num_verts_ = static_cast<int>(bx.shape[1]);
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_verts_)
                throw std::runtime_error("par_v must have shape (3, num_verts)");
            if (br.ndim != 2 || br.shape[0] != 3 || br.shape[1] != num_verts_)
                throw std::runtime_error("par_rest must have shape (3, num_verts)");
            if (bt.ndim != 2 || bt.shape[0] != 4)
                throw std::runtime_error("tet must have shape (4, num_tets)");
            num_tets_ = static_cast<int>(bt.shape[1]);
            rho_ = rho;
            mu_ = mu;
            lam_ = lam;
            dt_ = dt;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_v_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_rest_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_rest");
            ck(cudaMalloc(&d_tet_, sizeof(int) * 4 * num_tets_), "cudaMalloc tet");
            ck(cudaMalloc(&d_o_x_, sizeof(float) * 3 * num_verts_), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_v_, sizeof(float) * 3 * num_verts_), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_v_, bv.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_rest_, br.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_rest");
            ck(cudaMemcpy(d_tet_, bt.ptr, sizeof(int) * 4 * num_tets_,
                          cudaMemcpyHostToDevice), "H2D tet");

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
        // arrays, each of shape (3, num_verts).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_v)
        {
            auto bx = o_x.request(), bv = o_v.request();
            if (bx.ndim != 2 || bx.shape[0] != 3 || bx.shape[1] != num_verts_)
                throw std::runtime_error("o_x must have shape (3, num_verts)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_verts_)
                throw std::runtime_error("o_v must have shape (3, num_verts)");
            ck(cudaMemcpy(bx.ptr, d_o_x_, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(bv.ptr, d_o_v_, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~FemExplicit()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_v_);
            cudaFree(d_par_rest_);
            cudaFree(d_tet_);
            cudaFree(d_o_x_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_verts_ = 0, num_tets_ = 0;
        float rho_ = 0.0f, mu_ = 0.0f, lam_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_x, par_v and par_rest:
        // float32, (3, num_verts), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_v_ = nullptr;
        float *d_par_rest_ = nullptr;

        // Input device buffer, laid out exactly as tet: int32, (4, num_tets),
        // row-major. compute() may overwrite it.
        int *d_tet_ = nullptr;

        // Output device buffers, laid out exactly as o_x and o_v: float32,
        // (3, num_verts), row-major. compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_verts_, num_tets_ and the scalar parameters. Allocation only: no
        // kernel launches, copies, memsets or other GPU work, no device,
        // stream or kernel configuration, no creation of streams, events, CUDA
        // graphs or library handles, and nothing that reads the input data.
        // Size queries that launch nothing and read-only property queries are
        // fine. Storage sized by the input data belongs in compute() (timed),
        // or reserve a bound here.
        void allocate() {}

        // compute(): the whole step, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(fem_explicit_gen, m)
{
    m.doc() = "pybind11 + CUDA: one explicit finite-element elasticity step";

    py::class_<gen_impl::FemExplicit>(m, "FemExplicit")
        .def(py::init<>())
        .def("input", &gen_impl::FemExplicit::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("par_rest"), py::arg("tet"),
             py::arg("rho"), py::arg("mu"), py::arg("lam"), py::arg("dt"),
             "Input the vertex positions par_x, velocities par_v and rest "
             "positions par_rest, the tetrahedron list tet, and the density, "
             "the Lame parameters and the timestep, copy the arrays to the "
             "device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::FemExplicit::exec,
             "Run one explicit finite-element step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::FemExplicit::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
