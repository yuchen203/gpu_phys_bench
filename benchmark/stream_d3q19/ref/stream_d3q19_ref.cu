#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Pull streaming, f_out[i, x, y, z] = f_in[i, x - cx, y - cy, z - cz],
    // periodic in all axes. One block row per (i, x, y) z-row: LANES threads
    // walk the row, ROWS rows per block.
    constexpr int LANES = 64;
    constexpr int ROWS = 4;

    __constant__ int c_cx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
    __constant__ int c_cy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
    __constant__ int c_cz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};

    // res_z % 4 == 0: each thread moves one float4 of the row; the one-element
    // z shift takes the missing lane from the neighbouring float4 (wrapped at
    // the row ends), which is an L1 hit.
    __global__ __launch_bounds__(LANES * ROWS) void stream_vec_kernel(
        const float4 *__restrict__ f_in, float4 *__restrict__ f_out,
        int rx, int ry, int nv)
    {
        const int nby = (ry + ROWS - 1) / ROWS;
        const int i = blockIdx.y;
        const int x = blockIdx.x / nby;
        const int y = (blockIdx.x - x * nby) * ROWS + threadIdx.y;
        if (y >= ry)
            return;

        const int cx = c_cx[i], cy = c_cy[i], cz = c_cz[i];

        int sx = x - cx;
        sx = (sx < 0) ? (sx + rx) : ((sx >= rx) ? (sx - rx) : sx);
        int sy = y - cy;
        sy = (sy < 0) ? (sy + ry) : ((sy >= ry) ? (sy - ry) : sy);

        const size_t out_base = ((size_t)(i * (size_t)rx + x) * ry + y) * nv;
        const size_t in_base = ((size_t)(i * (size_t)rx + sx) * ry + sy) * nv;

        const float4 *__restrict__ src = f_in + in_base;
        float4 *__restrict__ dst = f_out + out_base;

        if (cz == 0)
        {
            for (int v = threadIdx.x; v < nv; v += LANES)
                dst[v] = __ldg(src + v);
        }
        else if (cz > 0)
        {
            for (int v = threadIdx.x; v < nv; v += LANES)
            {
                const float4 a = __ldg(src + v);
                const int vp = (v == 0) ? (nv - 1) : (v - 1);
                const float w = __ldg(&src[vp].w);
                dst[v] = make_float4(w, a.x, a.y, a.z);
            }
        }
        else
        {
            for (int v = threadIdx.x; v < nv; v += LANES)
            {
                const float4 a = __ldg(src + v);
                const int vn = (v == nv - 1) ? 0 : (v + 1);
                const float xx = __ldg(&src[vn].x);
                dst[v] = make_float4(a.y, a.z, a.w, xx);
            }
        }
    }

    // Any res_z: one float per thread.
    __global__ __launch_bounds__(LANES * ROWS) void stream_scalar_kernel(
        const float *__restrict__ f_in, float *__restrict__ f_out,
        int rx, int ry, int rz)
    {
        const int nby = (ry + ROWS - 1) / ROWS;
        const int i = blockIdx.y;
        const int x = blockIdx.x / nby;
        const int y = (blockIdx.x - x * nby) * ROWS + threadIdx.y;
        if (y >= ry)
            return;

        const int cx = c_cx[i], cy = c_cy[i], cz = c_cz[i];

        int sx = x - cx;
        sx = (sx < 0) ? (sx + rx) : ((sx >= rx) ? (sx - rx) : sx);
        int sy = y - cy;
        sy = (sy < 0) ? (sy + ry) : ((sy >= ry) ? (sy - ry) : sy);

        const size_t out_base = ((size_t)(i * (size_t)rx + x) * ry + y) * rz;
        const size_t in_base = ((size_t)(i * (size_t)rx + sx) * ry + sy) * rz;

        for (int z = threadIdx.x; z < rz; z += LANES)
        {
            int sz = z - cz;
            sz = (sz < 0) ? (sz + rz) : ((sz >= rz) ? (sz - rz) : sz);
            f_out[out_base + z] = __ldg(f_in + in_base + sz);
        }
    }

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class StreamD3Q19
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, copy it into a device buffer of the
        // same layout, allocate a device buffer for the output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> par_f)
        {
            auto bf = par_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 19)
                throw std::runtime_error("par_f must have shape (19, res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bf.shape[1]);
            res_y_ = static_cast<int>(bf.shape[2]);
            res_z_ = static_cast<int>(bf.shape[3]);

            const size_t bytes = sizeof(float) * 19 * res_x_ * res_y_ * res_z_;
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
        // array of shape (19, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 19 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (19, res_x, res_y, res_z)");
            const size_t bytes = sizeof(float) * 19 * res_x_ * res_y_ * res_z_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~StreamD3Q19()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;

        // Input device buffer, laid out exactly as par_f: float32,
        // (19, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (19, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate() {}

        void compute()
        {
            dim3 block(LANES, ROWS, 1);
            dim3 grid(res_x_ * ((res_y_ + ROWS - 1) / ROWS), 19, 1);

            if (res_z_ % 4 == 0)
                stream_vec_kernel<<<grid, block>>>((const float4 *)d_par_f_,
                                                   (float4 *)d_o_f_, res_x_, res_y_,
                                                   res_z_ / 4);
            else
                stream_scalar_kernel<<<grid, block>>>(d_par_f_, d_o_f_, res_x_,
                                                      res_y_, res_z_);
        }

        void release() {}
    };

} // namespace ref_impl

PYBIND11_MODULE(stream_d3q19_ref, m)
{
    m.doc() = "pybind11 + CUDA: D3Q19 lattice Boltzmann streaming";

    py::class_<ref_impl::StreamD3Q19>(m, "StreamD3Q19")
        .def(py::init<>())
        .def("input", &ref_impl::StreamD3Q19::input,
             py::arg("par_f"),
             "Input the distribution functions par_f, copy the array to the "
             "device and allocate.")
        .def("exec", &ref_impl::StreamD3Q19::exec,
             "Run the streaming step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::StreamD3Q19::output,
             py::arg("o_f"),
             "Output the streamed distributions back into a numpy array.");
}
