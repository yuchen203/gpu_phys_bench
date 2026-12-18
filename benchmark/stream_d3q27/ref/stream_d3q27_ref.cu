#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Lattice velocities (cx, cy, cz), numbered as in the task description.
    __constant__ int c_dir[27 * 3] = {
        0, 0, 0,
        1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1,
        1, 1, 0, -1, -1, 0, 1, -1, 0, -1, 1, 0,
        1, 0, 1, -1, 0, -1, 1, 0, -1, -1, 0, 1,
        0, 1, 1, 0, -1, -1, 0, 1, -1, 0, -1, 1,
        1, 1, 1, -1, -1, -1, 1, 1, -1, -1, -1, 1,
        1, -1, 1, -1, 1, -1, -1, 1, 1, 1, -1, -1};

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Pull streaming, f_out[i, x, y, z] = f_in[i, x - cx, y - cy, z - cz],
    // periodic in all axes.
    //
    // res_z % 4 == 0: a block is `by` whole z-rows of nv = res_z / 4 float4s
    // (nv * by a multiple of 32, so warps never straddle a block). The
    // one-element z shift takes the missing lane from the neighbouring thread
    // by shuffle, or from memory at warp and row edges (wrapped at row ends).
    // Blocks are (x, y-tile) in gridDim.x and direction in gridDim.y.
    __global__ void __launch_bounds__(512) stream_vec4(
        const float4 *__restrict__ in, float4 *__restrict__ out,
        int rx, int ry, int nv)
    {
        const int i = blockIdx.y;
        const int cx = c_dir[3 * i];
        const int cy = c_dir[3 * i + 1];
        const int cz = c_dir[3 * i + 2];

        const int ytiles = (ry + blockDim.y - 1) / blockDim.y;
        const int x = blockIdx.x / ytiles;
        const int v = threadIdx.x;
        const unsigned lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31u;

        int y = (blockIdx.x - x * ytiles) * blockDim.y + threadIdx.y;
        const bool store = (y < ry);
        if (!store)
            y = ry - 1;

        int sx = x - cx;
        sx += (sx < 0) ? rx : ((sx >= rx) ? -rx : 0);
        int sy = y - cy;
        sy += (sy < 0) ? ry : ((sy >= ry) ? -ry : 0);

        const long long src = ((((long long)i * rx + sx) * ry) + sy) * nv;
        const float4 a = in[src + v];

        float4 r;
        if (cz == 0)
        {
            r = a;
        }
        else if (cz > 0)
        {
            float pw = __shfl_up_sync(0xffffffffu, a.w, 1);
            if (lane == 0u || v == 0)
            {
                const int vp = (v == 0) ? (nv - 1) : (v - 1);
                pw = reinterpret_cast<const float *>(in)[(src + vp) * 4 + 3];
            }
            r = make_float4(pw, a.x, a.y, a.z);
        }
        else
        {
            float nx = __shfl_down_sync(0xffffffffu, a.x, 1);
            if (lane == 31u || v == nv - 1)
            {
                const int vn = (v == nv - 1) ? 0 : (v + 1);
                nx = reinterpret_cast<const float *>(in)[(src + vn) * 4];
            }
            r = make_float4(a.y, a.z, a.w, nx);
        }

        if (store)
            __stcs(&out[((((long long)i * rx + x) * ry) + y) * nv + v], r);
    }

    // Any res_z: one float per thread, grid-stride over the cells of one
    // direction (blockIdx.y).
    __global__ void stream_scalar(const float *__restrict__ in,
                                  float *__restrict__ out,
                                  int rx, int ry, int rz, long long ncell)
    {
        const long long stride = (long long)gridDim.x * blockDim.x;
        const int i = blockIdx.y;
        const int cx = c_dir[3 * i];
        const int cy = c_dir[3 * i + 1];
        const int cz = c_dir[3 * i + 2];
        for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
             c < ncell; c += stride)
        {
            const int z = (int)(c % rz);
            const long long t = c / rz;
            const int y = (int)(t % ry);
            const int x = (int)(t / ry);
            int sx = x - cx;
            sx += (sx < 0) ? rx : ((sx >= rx) ? -rx : 0);
            int sy = y - cy;
            sy += (sy < 0) ? ry : ((sy >= ry) ? -ry : 0);
            int sz = z - cz;
            sz += (sz < 0) ? rz : ((sz >= rz) ? -rz : 0);
            const long long base = (long long)i * ncell;
            out[base + c] = in[base + ((long long)sx * ry + sy) * rz + sz];
        }
    }

    class StreamD3Q27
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
            if (bf.ndim != 4 || bf.shape[0] != 27)
                throw std::runtime_error("par_f must have shape (27, res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bf.shape[1]);
            res_y_ = static_cast<int>(bf.shape[2]);
            res_z_ = static_cast<int>(bf.shape[3]);

            const size_t bytes = sizeof(float) * 27 * res_x_ * res_y_ * res_z_;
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
        // array of shape (27, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 27 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (27, res_x, res_y, res_z)");
            const size_t bytes = sizeof(float) * 27 * res_x_ * res_y_ * res_z_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~StreamD3Q27()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;

        // Input device buffer, laid out exactly as par_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate() {}

        void compute()
        {
            const long long ncell = (long long)res_x_ * res_y_ * res_z_;
            const int nv = res_z_ / 4;
            // Largest row count per block with whole warps and <= 512 threads.
            int by = 0;
            if (res_z_ % 4 == 0 && nv > 0 && nv <= 512)
                for (by = 32; by > 0 && ((nv * by) % 32 != 0 || nv * by > 512); --by)
                    ;
            if (by > 0)
            {
                dim3 block(nv, by);
                const int ytiles = (res_y_ + by - 1) / by;
                dim3 grid(ytiles * res_x_, 27);
                stream_vec4<<<grid, block>>>((const float4 *)d_par_f_,
                                             (float4 *)d_o_f_, res_x_, res_y_, nv);
            }
            else
            {
                const int threads = 256;
                long long nb = (ncell + threads - 1) / threads;
                if (nb > 65535)
                    nb = 65535;
                dim3 grid((unsigned)nb, 27);
                stream_scalar<<<grid, threads>>>(d_par_f_, d_o_f_, res_x_, res_y_,
                                                 res_z_, ncell);
            }
        }

        void release() {}
    };

} // namespace ref_impl

PYBIND11_MODULE(stream_d3q27_ref, m)
{
    m.doc() = "pybind11 + CUDA: D3Q27 lattice Boltzmann streaming";

    py::class_<ref_impl::StreamD3Q27>(m, "StreamD3Q27")
        .def(py::init<>())
        .def("input", &ref_impl::StreamD3Q27::input,
             py::arg("par_f"),
             "Input the distribution functions par_f, copy the array to the "
             "device and allocate.")
        .def("exec", &ref_impl::StreamD3Q27::exec,
             "Run the streaming step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::StreamD3Q27::output,
             py::arg("o_f"),
             "Output the streamed distributions back into a numpy array.");
}
