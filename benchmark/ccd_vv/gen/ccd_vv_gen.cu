#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace gen_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it comes within the cloth's thickness of another vertex. Every
    // vertex travels in a straight line from its start position to its proposed
    // end position over a step of duration 1, so the squared separation of a
    // pair is a quadratic in time and a contact is where that quadratic first
    // falls to the squared thickness. The quadratic, the order its cases are
    // taken in, the arrangement its root is formed by and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32 and C-contiguous:
    //
    //   par_x[c, i]  shape (3, num_vertices): component c of vertex i's
    //                position at the start of the step, c = 0, 1, 2 for x, y, z
    //   par_y[c, i]  shape (3, num_vertices): the same for its proposed
    //                position at the end of the step
    //
    // The vertex count is inferred from those shapes. par_h is the thickness, a
    // single positive scalar. There is no connectivity array: the query has no
    // use for one.
    //
    // --- the query ---------------------------------------------------------
    // For vertices i and j, with D0 = x_i - x_j and dD = (y_i - y_j) - D0, the
    // squared separation less the squared thickness is
    //
    //   g(t) = a t^2 + b t + c,   a = dD . dD,  b = 2 (D0 . dD),
    //                             c = D0 . D0 - h^2
    //
    // and the pair's time of impact is the smallest t in [0, 1] with g(t) <= 0:
    // 0 if c <= 0; none if b >= 0, which also covers a pair that is not moving
    // relative to each other; none if b^2 - 4ac < 0; and otherwise c / q with
    // q = -(b - s) / 2 and s the square root of the discriminant, which is the
    // smaller root and the one formed away from the cancellation. An impact
    // later than the end of the step does not count. A vertex is not tested
    // against itself and nothing else is excluded, and the coefficients do not
    // depend on which vertex is written first, so a pair has one time of impact
    // belonging to both.
    //
    // A vertex sweeps a segment during the step rather than staying where it
    // starts; the pair touches at a distance rather than at a point, so the
    // thickness has to be allowed for in the search as well as in the test; and
    // both sides of the query are the same kind of object, so every pair is
    // found twice unless something is done about it.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // other. A vertex that meets nothing reports 1, the end of the step.
    // Nothing is written to disk: the caller supplies the destination array and
    // output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class CcdVv
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   float par_h)
        {
            auto bx = par_x.request(), by = par_y.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (!(par_h > 0.0f))
                throw std::runtime_error("par_h must be positive");
            par_h_ = par_h;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");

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

        ~CcdVv()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_o_toi_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0;
        float par_h_ = 0.0f;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== Implement below. You may add members, device functions and
        // kernels. =====

        // allocate(): called once, at the end of input(). Allocate the extra
        // memory compute() needs (device memory with cudaMalloc or its
        // variants, pinned host memory with cudaMallocHost), sized from
        // num_vertices_ and the thickness par_h_. Allocation only: no kernel
        // launches, copies, memsets or other GPU work, no device, stream or
        // kernel configuration, no creation of streams, events, CUDA graphs or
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

PYBIND11_MODULE(ccd_vv_gen, m)
{
    m.doc() = "pybind11 + CUDA: vertex-vertex continuous collision detection for cloth";

    py::class_<gen_impl::CcdVv>(m, "CcdVv")
        .def(py::init<>())
        .def("input", &gen_impl::CcdVv::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_h"),
             "Input the start and end vertex positions and the thickness, copy"
             " the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &gen_impl::CcdVv::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &gen_impl::CcdVv::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
