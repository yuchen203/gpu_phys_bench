#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it passes through a triangle of the same mesh. Every vertex travels
    // in a straight line from its start position to its proposed end position
    // over a step of duration 1, so the signed volume of the tetrahedron a
    // vertex spans with a triangle is a cubic in time, and a crossing is a root
    // of it at which the vertex is also over the triangle. The cubic, the
    // procedure that locates its roots, the inside test and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32, par_face is int32, and all are C-contiguous:
    //
    //   par_x[c, i]    shape (3, num_vertices): component c of vertex i's
    //                  position at the start of the step, c = 0, 1, 2 for
    //                  x, y, z
    //   par_y[c, i]    shape (3, num_vertices): the same for its proposed
    //                  position at the end of the step
    //   par_face[k, f] shape (3, num_faces): the k-th corner of face f,
    //                  an index into the vertices
    //
    // The vertex count and the face count are inferred from those shapes.
    //
    // --- the query ---------------------------------------------------------
    // For a vertex p and a triangle (a, b, c), with A = b - a, B = c - a and
    // C = p - a each linear in t, the cubic f(t) = C . (A x B) has
    //
    //   k0 = A0 x B0,  k1 = A0 x dB + dA x B0,  k2 = dA x dB
    //   c0 = C0 . k0,  c1 = C0 . k1 + dC . k0
    //   c2 = C0 . k2 + dC . k1,  c3 = dC . k2
    //
    // Its roots in [0, 1] are taken in increasing order, isolated by the roots
    // of the derivative and then located by exactly thirty bisections, and the
    // first one at which the vertex is over the triangle -- all three
    // barycentric weights at least zero -- is the pair's time of impact. A
    // crossing that fails that test does not end the search. A vertex is never
    // tested against a triangle it is a corner of.
    //
    // A vertex sweeps a segment during the step and a triangle sweeps the
    // volume between its two poses, so neither is where it starts, and a
    // triangle's bound is much larger than a vertex's.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // triangle. A vertex that passes through nothing reports 1, the end of the
    // step. Nothing is written to disk: the caller supplies the destination
    // array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class CcdVf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, copy each input array
        // into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   py::array_t<int, py::array::c_style> par_face)
        {
            auto bx = par_x.request(), by = par_y.request(), bf = par_face.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (bf.ndim != 2 || bf.shape[0] != 3)
                throw std::runtime_error("par_face must have shape (3, num_faces)");
            num_faces_ = static_cast<int>(bf.shape[1]);

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_par_face_, sizeof(int) * 3 * num_faces_), "cudaMalloc par_face");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");
            ck(cudaMemcpy(d_par_face_, bf.ptr, sizeof(int) * 3 * num_faces_,
                          cudaMemcpyHostToDevice), "H2D par_face");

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
        // array of shape (num_vertices,).
        void output(py::array_t<float, py::array::c_style> o_toi)
        {
            auto bt = o_toi.request();
            if (bt.ndim != 1 || bt.shape[0] != num_vertices_)
                throw std::runtime_error("o_toi must have shape (num_vertices,)");
            ck(cudaMemcpy(bt.ptr, d_o_toi_, sizeof(float) * num_vertices_,
                          cudaMemcpyDeviceToHost), "D2H o_toi");
        }

        ~CcdVf()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_par_face_);
            cudaFree(d_o_toi_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0, num_faces_ = 0;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Input device buffer, laid out exactly as par_face: int32,
        // (3, num_faces), row-major. compute() may overwrite it.
        int *d_par_face_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_vertices_ and num_faces_. Allocation only: no kernel launches,
        // copies, memsets or other GPU work, no device, stream or kernel
        // configuration, no creation of streams, events, CUDA graphs or
        // library handles, and nothing that reads the input data. Size queries
        // that launch nothing and read-only property queries are fine. Storage
        // sized by the input data belongs in compute() (timed), or reserve a
        // bound here.
        void allocate() {}

        // compute(): the whole query, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(ccd_vf_gen, m)
{
    m.doc() = "pybind11 + CUDA: vertex-face continuous collision detection for cloth";

    py::class_<gen_impl::CcdVf>(m, "CcdVf")
        .def(py::init<>())
        .def("input", &gen_impl::CcdVf::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_face"),
             "Input the start and end vertex positions and the triangle "
             "indices, copy the arrays to the device and allocate.")
        .def("exec", &gen_impl::CcdVf::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::CcdVf::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
