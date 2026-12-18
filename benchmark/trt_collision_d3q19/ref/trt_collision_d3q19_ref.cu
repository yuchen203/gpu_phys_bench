#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    constexpr int kBlock = 256;

    // TRT collision of one cell in registers. Pairs (i, i+1) for odd i are
    // opposite directions; S = f_i + f_i*, D = f_i - f_i*. m = rho u is the
    // momentum, so with base = rho (1 - 1.5 u.u) and cm = c_i . m:
    //   eq^+ = w (base + 4.5 cm^2 / rho),  eq^- = 3 w cm.
    __device__ __forceinline__ void trt_cell(float f[19], float op, float om)
    {
        const float S1 = f[1] + f[2], D1 = f[1] - f[2];
        const float S3 = f[3] + f[4], D3 = f[3] - f[4];
        const float S5 = f[5] + f[6], D5 = f[5] - f[6];
        const float S7 = f[7] + f[8], D7 = f[7] - f[8];
        const float S9 = f[9] + f[10], D9 = f[9] - f[10];
        const float S11 = f[11] + f[12], D11 = f[11] - f[12];
        const float S13 = f[13] + f[14], D13 = f[13] - f[14];
        const float S15 = f[15] + f[16], D15 = f[15] - f[16];
        const float S17 = f[17] + f[18], D17 = f[17] - f[18];

        const float rho = f[0] + (((S1 + S3) + (S5 + S7)) + ((S9 + S11) + (S13 + S15))) + S17;
        const float mx = ((D1 + D7) + (D9 + D11)) + D13;
        const float my = ((D3 + D7) - D9) + (D15 + D17);
        const float mz = ((D5 + D11) - D13) + (D15 - D17);

        const float inv_rho = __frcp_rn(rho);
        const float mm = mx * mx + my * my + mz * mz;

        const float base = rho - 1.5f * mm * inv_rho;
        const float q = 4.5f * inv_rho;

        const float w0 = 1.0f / 3.0f, w1 = 1.0f / 18.0f, w2 = 1.0f / 36.0f;

        f[0] = f[0] - op * (f[0] - w0 * base);

#define TRT_PAIR(W, S, D, CM, IA, IB)                              \
        {                                                          \
            const float cm = (CM);                                 \
            const float eqp = (W) * (base + q * cm * cm);           \
            const float eqm = (3.0f * (W)) * cm;                    \
            const float A = op * (0.5f * (S) - eqp);                \
            const float B = om * (0.5f * (D) - eqm);                \
            const float fa = f[IA], fb = f[IB];                     \
            f[IA] = fa - A - B;                                     \
            f[IB] = fb - A + B;                                     \
        }

        TRT_PAIR(w1, S1, D1, mx, 1, 2)
        TRT_PAIR(w1, S3, D3, my, 3, 4)
        TRT_PAIR(w1, S5, D5, mz, 5, 6)
        TRT_PAIR(w2, S7, D7, mx + my, 7, 8)
        TRT_PAIR(w2, S9, D9, mx - my, 9, 10)
        TRT_PAIR(w2, S11, D11, mx + mz, 11, 12)
        TRT_PAIR(w2, S13, D13, mx - mz, 13, 14)
        TRT_PAIR(w2, S15, D15, my + mz, 15, 16)
        TRT_PAIR(w2, S17, D17, my - mz, 17, 18)
#undef TRT_PAIR
    }

    // One thread per VEC consecutive cells: each of the 19 rows is read and
    // written as one VT (float2 / float4) per thread.
    template <int VEC, typename VT>
    __global__ __launch_bounds__(kBlock) void trt_kernel_vec(const VT *__restrict__ f,
                                                          VT *__restrict__ fo,
                                                          long long nvec,
                                                          float op, float om)
    {
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= nvec)
            return;

        union U
        {
            VT v;
            float s[VEC];
        };
        U r[19];

#pragma unroll
        for (int i = 0; i < 19; ++i)
            r[i].v = f[(long long)i * nvec + idx];

#pragma unroll
        for (int k = 0; k < VEC; ++k)
        {
            float c[19];
#pragma unroll
            for (int i = 0; i < 19; ++i)
                c[i] = r[i].s[k];
            trt_cell(c, op, om);
#pragma unroll
            for (int i = 0; i < 19; ++i)
                r[i].s[k] = c[i];
        }

#pragma unroll
        for (int i = 0; i < 19; ++i)
            fo[(long long)i * nvec + idx] = r[i].v;
    }

    // Any cell count: one cell per thread.
    __global__ __launch_bounds__(kBlock) void trt_kernel_scalar(const float *__restrict__ f,
                                                                float *__restrict__ fo,
                                                                long long ncells,
                                                                float op, float om)
    {
        long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= ncells)
            return;
        float c[19];
#pragma unroll
        for (int i = 0; i < 19; ++i)
            c[i] = f[(long long)i * ncells + idx];
        trt_cell(c, op, om);
#pragma unroll
        for (int i = 0; i < 19; ++i)
            fo[(long long)i * ncells + idx] = c[i];
    }

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class TrtCollisionD3Q19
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
            if (bf.ndim != 2 || bf.shape[0] != 19)
                throw std::runtime_error("par_f must have shape (19, num_cells)");
            num_cells_ = static_cast<int>(bf.shape[1]);
            omega_plus_ = omega_plus;
            omega_minus_ = omega_minus;

            const size_t bytes = sizeof(float) * 19 * num_cells_;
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
        // array of shape (19, num_cells).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 19 || bf.shape[1] != num_cells_)
                throw std::runtime_error("o_f must have shape (19, num_cells)");
            const size_t bytes = sizeof(float) * 19 * num_cells_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~TrtCollisionD3Q19()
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
        // (19, num_cells), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (19, num_cells), row-major. compute() writes the result here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate() {}

        void compute()
        {
            const long long ncells = num_cells_;
            if (ncells > 0)
            {
                const int block = kBlock;
                if (ncells % 2 == 0)
                {
                    const long long nvec = ncells / 2;
                    const long long grid = (nvec + block - 1) / block;
                    trt_kernel_vec<2, float2><<<(unsigned)grid, block>>>(
                        reinterpret_cast<const float2 *>(d_par_f_),
                        reinterpret_cast<float2 *>(d_o_f_), nvec,
                        omega_plus_, omega_minus_);
                }
                else
                {
                    const long long grid = (ncells + block - 1) / block;
                    trt_kernel_scalar<<<(unsigned)grid, block>>>(
                        d_par_f_, d_o_f_, ncells, omega_plus_, omega_minus_);
                }
            }
        }

        void release() {}
    };

} // namespace ref_impl

PYBIND11_MODULE(trt_collision_d3q19_ref, m)
{
    m.doc() = "pybind11 + CUDA: D3Q19 lattice Boltzmann TRT collision";

    py::class_<ref_impl::TrtCollisionD3Q19>(m, "TrtCollisionD3Q19")
        .def(py::init<>())
        .def("input", &ref_impl::TrtCollisionD3Q19::input,
             py::arg("par_f"), py::arg("omega_plus"), py::arg("omega_minus"),
             "Input the distribution functions par_f and the two relaxation "
             "rates omega_plus and omega_minus, copy the array to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::TrtCollisionD3Q19::exec,
             "Run the TRT collision on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::TrtCollisionD3Q19::output,
             py::arg("o_f"),
             "Output the post-collision distributions back into a numpy array.");
}
