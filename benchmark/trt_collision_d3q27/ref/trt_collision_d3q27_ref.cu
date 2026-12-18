#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    constexpr int kBlock = 256;

    // V consecutive cells of one row, moved as a single aligned load/store.
    template <int V>
    struct alignas(4 * V) VecF
    {
        float v[V];
    };

    // TRT collision of lane v of the V cells in g, in registers. Pairs
    // (i, i+1) for odd i are opposite directions; s = f_i + f_i*,
    // d = f_i - f_i*, cu = c_i . u. With base = 1 - 1.5 u.u:
    //   om+ (f^+ - eq^+) = om+/2 s - om+ w rho (base + 4.5 cu^2)
    //   om- (f^- - eq^-) = om-/2 d - om- 3 w rho cu
    template <int V>
    __device__ __forceinline__ void collide_lane(VecF<V> *g, int v,
                                                 float om_p, float om_m)
    {
#define F(i) (g[i].v[v])
        const float f0 = F(0);

        const float s1 = F(1) + F(2), d1 = F(1) - F(2);
        const float s2 = F(3) + F(4), d2 = F(3) - F(4);
        const float s3 = F(5) + F(6), d3 = F(5) - F(6);
        const float s4 = F(7) + F(8), d4 = F(7) - F(8);
        const float s5 = F(9) + F(10), d5 = F(9) - F(10);
        const float s6 = F(11) + F(12), d6 = F(11) - F(12);
        const float s7 = F(13) + F(14), d7 = F(13) - F(14);
        const float s8 = F(15) + F(16), d8 = F(15) - F(16);
        const float s9 = F(17) + F(18), d9 = F(17) - F(18);
        const float s10 = F(19) + F(20), d10 = F(19) - F(20);
        const float s11 = F(21) + F(22), d11 = F(21) - F(22);
        const float s12 = F(23) + F(24), d12 = F(23) - F(24);
        const float s13 = F(25) + F(26), d13 = F(25) - F(26);

        const float rho = f0 + (((s1 + s2) + (s3 + s4)) + ((s5 + s6) + (s7 + s8)))
                          + (((s9 + s10) + (s11 + s12)) + s13);

        const float mx = ((d1 + d4) + (d5 + d6)) + ((d7 + d10) + (d11 + d12)) - d13;
        const float my = ((d2 + d4) - (d5 - d8)) + ((d9 + d10) + (d11 - d12)) + d13;
        const float mz = ((d3 + d6) - (d7 - d8)) + ((d10 - d9) - (d11 - d12)) + d13;

        const float inv_rho = __frcp_rn(rho);
        const float ux = mx * inv_rho;
        const float uy = my * inv_rho;
        const float uz = mz * inv_rho;

        const float usq = ux * ux + uy * uy + uz * uz;
        const float base = 1.0f - 1.5f * usq;

        const float hp = 0.5f * om_p;
        const float hm = 0.5f * om_m;

        const float p0 = om_p * rho * (8.0f / 27.0f);
        const float p1 = om_p * rho * (2.0f / 27.0f);
        const float p2 = om_p * rho * (1.0f / 54.0f);
        const float p3 = om_p * rho * (1.0f / 216.0f);
        const float q1 = om_m * rho * (3.0f * 2.0f / 27.0f);
        const float q2 = om_m * rho * (3.0f * 1.0f / 54.0f);
        const float q3 = om_m * rho * (3.0f * 1.0f / 216.0f);

        F(0) = f0 - (om_p * f0 - p0 * base);

#define PAIR(a, b, s, d, cu, P, Q)                                            \
    {                                                                         \
        const float cu_ = (cu);                                               \
        const float A_ = hp * (s) - (P) * (base + 4.5f * cu_ * cu_);          \
        const float B_ = hm * (d) - (Q) * cu_;                                \
        const float fa_ = F(a), fb_ = F(b);                                   \
        F(a) = fa_ - A_ - B_;                                                 \
        F(b) = fb_ - A_ + B_;                                                 \
    }

        PAIR(1, 2, s1, d1, ux, p1, q1)
        PAIR(3, 4, s2, d2, uy, p1, q1)
        PAIR(5, 6, s3, d3, uz, p1, q1)
        PAIR(7, 8, s4, d4, ux + uy, p2, q2)
        PAIR(9, 10, s5, d5, ux - uy, p2, q2)
        PAIR(11, 12, s6, d6, ux + uz, p2, q2)
        PAIR(13, 14, s7, d7, ux - uz, p2, q2)
        PAIR(15, 16, s8, d8, uy + uz, p2, q2)
        PAIR(17, 18, s9, d9, uy - uz, p2, q2)
        PAIR(19, 20, s10, d10, ux + uy + uz, p3, q3)
        PAIR(21, 22, s11, d11, ux + uy - uz, p3, q3)
        PAIR(23, 24, s12, d12, ux - uy + uz, p3, q3)
        PAIR(25, 26, s13, d13, uy + uz - ux, p3, q3)
#undef PAIR
#undef F
    }

    // One thread per V consecutive cells (n % V == 0).
    template <int V>
    __global__ __launch_bounds__(kBlock) void trt_collide(const float *__restrict__ f,
                                                       float *__restrict__ fo,
                                                       long long n,
                                                       float om_p, float om_m)
    {
        const long long idx = (blockIdx.x * (long long)blockDim.x + threadIdx.x) * V;
        if (idx >= n)
            return;

        VecF<V> g[27];
#pragma unroll
        for (int i = 0; i < 27; ++i)
            g[i] = *reinterpret_cast<const VecF<V> *>(f + i * n + idx);

#pragma unroll
        for (int v = 0; v < V; ++v)
            collide_lane<V>(g, v, om_p, om_m);

#pragma unroll
        for (int i = 0; i < 27; ++i)
            *reinterpret_cast<VecF<V> *>(fo + i * n + idx) = g[i];
    }

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class TrtCollisionD3Q27
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the array into
        // a device buffer of the same layout, allocate a device buffer for the
        // output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_f,
                   float omega_plus,
                   float omega_minus)
        {
            auto bf = par_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 27)
                throw std::runtime_error("par_f must have shape (27, num_cells)");
            num_cells_ = static_cast<int>(bf.shape[1]);
            omega_plus_ = omega_plus;
            omega_minus_ = omega_minus;

            const size_t bytes = sizeof(float) * 27 * num_cells_;
            ck(cudaMalloc(&d_par_f_, bytes), "cudaMalloc par_f");
            ck(cudaMalloc(&d_o_f_, bytes), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_f_, bf.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_f");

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
        // array of shape (27, num_cells).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 27 || bf.shape[1] != num_cells_)
                throw std::runtime_error("o_f must have shape (27, num_cells)");
            const size_t bytes = sizeof(float) * 27 * num_cells_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~TrtCollisionD3Q27()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_cells_ = 0;
        float omega_plus_ = 0.0f, omega_minus_ = 0.0f;

        // Input device buffer, laid out exactly as par_f: float32,
        // (27, num_cells), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (27, num_cells), row-major. compute() writes the result here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate() {}

        void compute()
        {
            const long long n = num_cells_;
            const int block = kBlock;
            if (n == 0)
                return;
            if (n % 2 == 0)
            {
                const long long threads = n / 2;
                const long long grid = (threads + block - 1) / block;
                trt_collide<2><<<(unsigned)grid, block>>>(d_par_f_, d_o_f_, n,
                                                          omega_plus_, omega_minus_);
            }
            else
            {
                const long long grid = (n + block - 1) / block;
                trt_collide<1><<<(unsigned)grid, block>>>(d_par_f_, d_o_f_, n,
                                                          omega_plus_, omega_minus_);
            }
        }

        void release() {}
    };

} // namespace ref_impl

PYBIND11_MODULE(trt_collision_d3q27_ref, m)
{
    m.doc() = "pybind11 + CUDA: D3Q27 lattice Boltzmann TRT collision";

    py::class_<ref_impl::TrtCollisionD3Q27>(m, "TrtCollisionD3Q27")
        .def(py::init<>())
        .def("input", &ref_impl::TrtCollisionD3Q27::input,
             py::arg("par_f"), py::arg("omega_plus"), py::arg("omega_minus"),
             "Input the distribution functions par_f and the two relaxation "
             "rates omega_plus and omega_minus, copy the array to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::TrtCollisionD3Q27::exec,
             "Run the TRT collision on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::TrtCollisionD3Q27::output,
             py::arg("o_f"),
             "Output the post-collision distributions back into a numpy array.");
}
