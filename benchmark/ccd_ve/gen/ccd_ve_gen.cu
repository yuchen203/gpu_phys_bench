#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it comes within the cloth's thickness of an edge of the same mesh.
    // Every vertex travels in a straight line from its start position to its
    // proposed end position over a step of duration 1. The nearest point of the
    // edge is the foot of the perpendicular pushed back onto the segment, so the
    // squared distance is not a polynomial in time and the contact times are
    // found by sampling it and then bisecting rather than by solving for them.
    // The distance, the sample count, the bisection count and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32, par_edge is int32, and all are C-contiguous:
    //
    //   par_x[c, i]     shape (3, num_vertices): component c of vertex i's
    //                   position at the start of the step, c = 0, 1, 2 for
    //                   x, y, z
    //   par_y[c, i]     shape (3, num_vertices): the same for its proposed
    //                   position at the end of the step
    //   par_edge[k, e]  shape (2, num_edges): endpoint k of edge e, an index
    //                   into the vertices
    //
    // The vertex count and the edge count are inferred from those shapes.
    // par_h is the thickness, a single positive scalar.
    //
    // --- the query ---------------------------------------------------------
    // For a vertex p and an edge (a, b), with E = b - a and W = p - a at time t,
    // the nearest point of the edge is at s = clamp((W . E) / (E . E), 0, 1),
    // s = 0 when E . E is 0, and
    //
    //   F(t) = | W - s E |^2 - h^2
    //
    // is at most 0 exactly when the pair is in contact. The pair's time of
    // impact is 0 if F(0) <= 0; otherwise F is evaluated at k / 64 for
    // k = 1 .. 64 in turn and the first k with F <= 0 brackets the crossing in
    // [ (k-1)/64 , k/64 ], which exactly thirty bisections then locate. If no
    // sample is at or below 0 the pair has no impact. A vertex is never tested
    // against an edge it is an endpoint of.
    //
    // Neither object stays where it starts, the two are not the same kind of
    // object and their bounds are not the same size, and the pair touches at a
    // distance rather than at a point, so the thickness has to be allowed for in
    // the search as well as in the test.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // edge it is not an endpoint of. A vertex that meets nothing reports 1, the
    // end of the step. Nothing is written to disk: the caller supplies the
    // destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class CcdVe
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   py::array_t<int, py::array::c_style> par_edge,
                   float par_h)
        {
            auto bx = par_x.request(), by = par_y.request(), be = par_edge.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (be.ndim != 2 || be.shape[0] != 2)
                throw std::runtime_error("par_edge must have shape (2, num_edges)");
            num_edges_ = static_cast<int>(be.shape[1]);
            if (!(par_h > 0.0f))
                throw std::runtime_error("par_h must be positive");
            par_h_ = par_h;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_par_edge_, sizeof(int) * 2 * num_edges_), "cudaMalloc par_edge");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");
            ck(cudaMemcpy(d_par_edge_, be.ptr, sizeof(int) * 2 * num_edges_,
                          cudaMemcpyHostToDevice), "H2D par_edge");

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

        ~CcdVe()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_par_edge_);
            cudaFree(d_o_toi_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0, num_edges_ = 0;
        float par_h_ = 0.0f;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Input device buffer, laid out exactly as par_edge: int32,
        // (2, num_edges), row-major. compute() may overwrite it.
        int *d_par_edge_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_vertices_, num_edges_ and the thickness par_h_. Allocation only:
        // no kernel launches, copies, memsets or other GPU work, no device,
        // stream or kernel configuration, no creation of streams, events, CUDA
        // graphs or library handles, and nothing that reads the input data.
        // Size queries that launch nothing and read-only property queries are
        // fine. Storage sized by the input data belongs in compute() (timed),
        // or reserve a bound here.
        void allocate() {}

        // compute(): the whole query, run between exec()'s CUDA events. Read
        // the input device buffers, write the output device buffers. All of
        // the algorithm's work happens here, on every call.
        void compute() {}

        // release(): free what allocate() allocated. Called by the destructor.
        void release() {}
    };

} // namespace gen_impl

PYBIND11_MODULE(ccd_ve_gen, m)
{
    m.doc() = "pybind11 + CUDA: vertex-edge continuous collision detection for cloth";

    py::class_<gen_impl::CcdVe>(m, "CcdVe")
        .def(py::init<>())
        .def("input", &gen_impl::CcdVe::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_edge"), py::arg("par_h"),
             "Input the start and end vertex positions, the edge endpoints and"
             " the thickness, copy the arrays to the device, keep the scalars,"
             " and allocate.")
        .def("exec", &gen_impl::CcdVe::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::CcdVe::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
