#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // One kernel does collision and streaming together (push): each thread
    // loads a cell's 19 distributions, relaxes them with TRT, and stores each
    // one at the neighbour its direction points to. The main kernel gives a
    // block one whole z-row (plus a second y-row when it fits): each thread
    // owns four consecutive z cells, loaded and stored as float4, and the two
    // values per direction that cross a float4 boundary along z are exchanged
    // through shared memory, so every global access is a full aligned float4.
    // Rows that do not fit that shape use a one-cell-per-thread kernel.
    //
    // Index arithmetic is templated on the index type: 32-bit when all 19
    // planes fit in an int, 64-bit otherwise.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // TRT collision of one cell; directions 2k-1 and 2k are opposites.

    __device__ __forceinline__ void collide(const float *f, float *post,
                                            float wp, float wm)
    {
        const float rho = ((((f[0] + f[1]) + (f[2] + f[3])) + ((f[4] + f[5]) + (f[6] + f[7]))) +
                           (((f[8] + f[9]) + (f[10] + f[11])) + ((f[12] + f[13]) + (f[14] + f[15])))) +
                          ((f[16] + f[17]) + f[18]);

        const float jx = (f[1] - f[2]) + (f[7] - f[8]) + (f[9] - f[10]) + (f[11] - f[12]) + (f[13] - f[14]);
        const float jy = (f[3] - f[4]) + (f[7] - f[8]) - (f[9] - f[10]) + (f[15] - f[16]) + (f[17] - f[18]);
        const float jz = (f[5] - f[6]) + (f[11] - f[12]) - (f[13] - f[14]) + (f[15] - f[16]) - (f[17] - f[18]);

        const float rinv = 1.0f / rho;
        const float jj = jx * jx + jy * jy + jz * jz;
        const float km = -1.5f * jj * rinv;

        post[0] = f[0] - wp * (f[0] - (1.0f / 3.0f) * (rho + km));

#define LBM_PAIR(i, w, cj)                                                    \
    {                                                                         \
        const float a = f[i], b = f[i + 1];                                   \
        const float cjj = (cj);                                               \
        const float E = (w) * (rho + km + (4.5f * cjj * cjj) * rinv);          \
        const float O = (3.0f * (w)) * cjj;                                    \
        const float s = 0.5f * (a + b), d = 0.5f * (a - b);                    \
        const float cp = wp * (s - E), cq = wm * (d - O);                      \
        post[i] = a - cp - cq;                                                \
        post[i + 1] = b - cp + cq;                                            \
    }
        LBM_PAIR(1, 1.0f / 18.0f, jx)
        LBM_PAIR(3, 1.0f / 18.0f, jy)
        LBM_PAIR(5, 1.0f / 18.0f, jz)
        LBM_PAIR(7, 1.0f / 36.0f, jx + jy)
        LBM_PAIR(9, 1.0f / 36.0f, jx - jy)
        LBM_PAIR(11, 1.0f / 36.0f, jx + jz)
        LBM_PAIR(13, 1.0f / 36.0f, jx - jz)
        LBM_PAIR(15, 1.0f / 36.0f, jy + jz)
        LBM_PAIR(17, 1.0f / 36.0f, jy - jz)
#undef LBM_PAIR
    }

    // Block (rz / 4, by): thread q holds z = 4q .. 4q+3 of row y.
    template <typename I>
    __global__ __launch_bounds__(256) void lbm_step_vec4_kernel(
        const float *__restrict__ fin, float *__restrict__ fout,
        int rx, int ry, int rz, I n, float wp, float wm)
    {
        extern __shared__ float shp[];

        const int bx = blockDim.x;
        const int q = threadIdx.x, ty = threadIdx.y;
        const int y = blockIdx.y * blockDim.y + ty;
        const int x = blockIdx.z;

        const I S = (I)ry * rz;
        const I row = x * S + (I)y * rz;

        float4 fv[19];
#pragma unroll
        for (int i = 0; i < 19; ++i)
            fv[i] = __ldg(reinterpret_cast<const float4 *>(fin + i * n + row) + q);

        float p0[19], p1[19], p2[19], p3[19];
        {
            float f[19];
#pragma unroll
            for (int i = 0; i < 19; ++i)
                f[i] = fv[i].x;
            collide(f, p0, wp, wm);
#pragma unroll
            for (int i = 0; i < 19; ++i)
                f[i] = fv[i].y;
            collide(f, p1, wp, wm);
#pragma unroll
            for (int i = 0; i < 19; ++i)
                f[i] = fv[i].z;
            collide(f, p2, wp, wm);
#pragma unroll
            for (int i = 0; i < 19; ++i)
                f[i] = fv[i].w;
            collide(f, p3, wp, wm);
        }

        const int ds = blockDim.y * bx;
        float *sh = shp + ty * bx + q;
        sh[0 * ds] = p3[5];
        sh[1 * ds] = p3[11];
        sh[2 * ds] = p3[14];
        sh[3 * ds] = p3[15];
        sh[4 * ds] = p3[18];
        sh[5 * ds] = p0[6];
        sh[6 * ds] = p0[12];
        sh[7 * ds] = p0[13];
        sh[8 * ds] = p0[16];
        sh[9 * ds] = p0[17];

        const I Px0 = x * S;
        const I Pxp = (x + 1 == rx ? 0 : x + 1) * S;
        const I Pxm = (x == 0 ? rx - 1 : x - 1) * S;
        const I Ry0 = (I)y * rz;
        const I Ryp = (I)(y + 1 == ry ? 0 : y + 1) * rz;
        const I Rym = (I)(y == 0 ? ry - 1 : y - 1) * rz;
        const float *shl = shp + ty * bx + (q == 0 ? bx - 1 : q - 1);
        const float *shr = shp + ty * bx + (q + 1 == bx ? 0 : q + 1);

        __syncthreads();

#define LBM_ST4(i, P, R, A, B, C, D)                                     \
    {                                                                    \
        float4 v;                                                        \
        v.x = (A); v.y = (B); v.z = (C); v.w = (D);                       \
        *(reinterpret_cast<float4 *>(fout + (i) * n + (P) + (R)) + q) = v; \
    }
        LBM_ST4(0, Px0, Ry0, p0[0], p1[0], p2[0], p3[0])
        LBM_ST4(1, Pxp, Ry0, p0[1], p1[1], p2[1], p3[1])
        LBM_ST4(2, Pxm, Ry0, p0[2], p1[2], p2[2], p3[2])
        LBM_ST4(3, Px0, Ryp, p0[3], p1[3], p2[3], p3[3])
        LBM_ST4(4, Px0, Rym, p0[4], p1[4], p2[4], p3[4])
        LBM_ST4(7, Pxp, Ryp, p0[7], p1[7], p2[7], p3[7])
        LBM_ST4(8, Pxm, Rym, p0[8], p1[8], p2[8], p3[8])
        LBM_ST4(9, Pxp, Rym, p0[9], p1[9], p2[9], p3[9])
        LBM_ST4(10, Pxm, Ryp, p0[10], p1[10], p2[10], p3[10])
        LBM_ST4(5, Px0, Ry0, shl[0 * ds], p0[5], p1[5], p2[5])
        LBM_ST4(11, Pxp, Ry0, shl[1 * ds], p0[11], p1[11], p2[11])
        LBM_ST4(14, Pxm, Ry0, shl[2 * ds], p0[14], p1[14], p2[14])
        LBM_ST4(15, Px0, Ryp, shl[3 * ds], p0[15], p1[15], p2[15])
        LBM_ST4(18, Px0, Rym, shl[4 * ds], p0[18], p1[18], p2[18])
        LBM_ST4(6, Px0, Ry0, p1[6], p2[6], p3[6], shr[5 * ds])
        LBM_ST4(12, Pxm, Ry0, p1[12], p2[12], p3[12], shr[6 * ds])
        LBM_ST4(13, Pxp, Ry0, p1[13], p2[13], p3[13], shr[7 * ds])
        LBM_ST4(16, Px0, Rym, p1[16], p2[16], p3[16], shr[8 * ds])
        LBM_ST4(17, Px0, Ryp, p1[17], p2[17], p3[17], shr[9 * ds])
#undef LBM_ST4
    }

    // Any shape: one cell per thread.
    template <typename I>
    __global__ __launch_bounds__(256) void lbm_step_kernel(
        const float *__restrict__ fin, float *__restrict__ fout,
        int rx, int ry, int rz, I n, float wp, float wm)
    {
        const int z = blockIdx.x * blockDim.x + threadIdx.x;
        const int y = blockIdx.y * blockDim.y + threadIdx.y;
        const int x = blockIdx.z;
        if (z >= rz || y >= ry)
            return;

        const I S = (I)ry * rz;
        const I idx = x * S + (I)y * rz + z;

        float f[19], post[19];
#pragma unroll
        for (int i = 0; i < 19; ++i)
            f[i] = __ldg(fin + idx + i * n);
        collide(f, post, wp, wm);

        const I Px0 = x * S;
        const I Pxp = (x + 1 == rx ? 0 : x + 1) * S;
        const I Pxm = (x == 0 ? rx - 1 : x - 1) * S;
        const I Ry0 = (I)y * rz;
        const I Ryp = (I)(y + 1 == ry ? 0 : y + 1) * rz;
        const I Rym = (I)(y == 0 ? ry - 1 : y - 1) * rz;
        const int Z0 = z;
        const int Zp = (z + 1 == rz ? 0 : z + 1);
        const int Zm = (z == 0 ? rz - 1 : z - 1);

        fout[0 * n + Px0 + Ry0 + Z0] = post[0];
        fout[1 * n + Pxp + Ry0 + Z0] = post[1];
        fout[2 * n + Pxm + Ry0 + Z0] = post[2];
        fout[3 * n + Px0 + Ryp + Z0] = post[3];
        fout[4 * n + Px0 + Rym + Z0] = post[4];
        fout[5 * n + Px0 + Ry0 + Zp] = post[5];
        fout[6 * n + Px0 + Ry0 + Zm] = post[6];
        fout[7 * n + Pxp + Ryp + Z0] = post[7];
        fout[8 * n + Pxm + Rym + Z0] = post[8];
        fout[9 * n + Pxp + Rym + Z0] = post[9];
        fout[10 * n + Pxm + Ryp + Z0] = post[10];
        fout[11 * n + Pxp + Ry0 + Zp] = post[11];
        fout[12 * n + Pxm + Ry0 + Zm] = post[12];
        fout[13 * n + Pxp + Ry0 + Zm] = post[13];
        fout[14 * n + Pxm + Ry0 + Zp] = post[14];
        fout[15 * n + Px0 + Ryp + Zp] = post[15];
        fout[16 * n + Px0 + Rym + Zm] = post[16];
        fout[17 * n + Px0 + Ryp + Zm] = post[17];
        fout[18 * n + Px0 + Rym + Zp] = post[18];
    }

    class LbmD3Q19
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_f,
                   float omega_plus,
                   float omega_minus)
        {
            auto bf = par_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 19 || bf.shape[1] < 1 || bf.shape[2] < 1 ||
                bf.shape[3] < 1)
                throw std::runtime_error("par_f must have shape (19, res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bf.shape[1]);
            res_y_ = static_cast<int>(bf.shape[2]);
            res_z_ = static_cast<int>(bf.shape[3]);
            num_cells_ = static_cast<long long>(res_x_) * res_y_ * res_z_;
            omega_plus_ = omega_plus;
            omega_minus_ = omega_minus;

            const size_t bytes = sizeof(float) * 19 * static_cast<size_t>(num_cells_);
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
            const size_t bytes = sizeof(float) * 19 * static_cast<size_t>(num_cells_);
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~LbmD3Q19()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        long long num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float omega_plus_ = 0.0f, omega_minus_ = 0.0f;

        // Input device buffer, laid out exactly as par_f: float32,
        // (19, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (19, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            rx_ = res_x_;
            ry_ = res_y_;
            rz_ = res_z_;
            wp_ = omega_plus_;
            wm_ = omega_minus_;

            wide_ = 19 * num_cells_ > static_cast<size_t>(INT32_MAX);

            // launch shape of the shared-memory vec4 kernel, if it fits
            bx_ = 0;
            by_ = 0;
            if (rz_ % 4 == 0 && rz_ / 4 >= 8 && rz_ / 4 <= 256)
            {
                const int bx = rz_ / 4;
                const int by = (ry_ % 2 == 0 && bx * 2 <= 256) ? 2 : 1;
                if (static_cast<size_t>(10) * bx * by * sizeof(float) <= 48 * 1024)
                {
                    bx_ = bx;
                    by_ = by;
                }
            }
        }

        void compute()
        {
            if (bx_)
            {
                const dim3 block(bx_, by_, 1);
                const dim3 grid(1, ry_ / by_, rx_);
                const size_t shmem = static_cast<size_t>(10) * bx_ * by_ * sizeof(float);
                if (wide_)
                    lbm_step_vec4_kernel<size_t><<<grid, block, shmem>>>(
                        d_par_f_, d_o_f_, rx_, ry_, rz_, num_cells_, wp_, wm_);
                else
                    lbm_step_vec4_kernel<int><<<grid, block, shmem>>>(
                        d_par_f_, d_o_f_, rx_, ry_, rz_, (int)num_cells_, wp_, wm_);
            }
            else
            {
                const dim3 block(32, 8, 1);
                const dim3 grid((rz_ + block.x - 1) / block.x,
                                (ry_ + block.y - 1) / block.y,
                                rx_);
                if (wide_)
                    lbm_step_kernel<size_t><<<grid, block>>>(
                        d_par_f_, d_o_f_, rx_, ry_, rz_, num_cells_, wp_, wm_);
                else
                    lbm_step_kernel<int><<<grid, block>>>(
                        d_par_f_, d_o_f_, rx_, ry_, rz_, (int)num_cells_, wp_, wm_);
            }
            ck(cudaGetLastError(), "lbm step");
        }

        void release() {}

        int rx_ = 0, ry_ = 0, rz_ = 0;
        bool wide_ = false;
        int bx_ = 0, by_ = 0;
        float wp_ = 0.0f, wm_ = 0.0f;
    };

} // namespace ref_impl

PYBIND11_MODULE(lbm_d3q19_ref, m)
{
    m.doc() = "pybind11 + CUDA: one D3Q19 lattice Boltzmann simulation step";

    py::class_<ref_impl::LbmD3Q19>(m, "LbmD3Q19")
        .def(py::init<>())
        .def("input", &ref_impl::LbmD3Q19::input,
             py::arg("par_f"), py::arg("omega_plus"), py::arg("omega_minus"),
             "Input the distribution functions par_f and the two relaxation "
             "rates omega_plus and omega_minus, copy the array to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::LbmD3Q19::exec,
             "Run one LBM simulation step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::LbmD3Q19::output,
             py::arg("o_f"),
             "Output the stepped distributions back into a numpy array.");
}
