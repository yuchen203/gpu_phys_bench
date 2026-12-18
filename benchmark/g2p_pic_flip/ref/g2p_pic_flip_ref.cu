#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace py = pybind11;

// G2P from a MAC grid. For each field in turn, new - alpha * old is written into a bricked copy
// (bricks of 4 x 2 x 2 nodes, so a 2x2x2 stencil touches few sectors and the field stays in
// L2), and every particle interpolates it: v = interp(new - alpha old) + alpha v_old, which is
// the PIC/FLIP blend (1 - alpha) interp(new) + alpha (v_old + interp(new - old)).
static const int SHX = 2, SHY = 1, SHZ = 1;
static const int SX = 1 << SHX, SY = 1 << SHY, SZ = 1 << SHZ;
static const int SHT = SHX + SHY + SHZ;

struct GridDims {
    int nx, ny, nz;
    int nx_1, ny_1, nz_1;
    int ty, tz;
};

__global__ __launch_bounds__(256) void k_fuse_swizzle(float* __restrict__ fused,
                                                      const float* __restrict__ g_new,
                                                      const float* __restrict__ g_old, GridDims d,
                                                      float alpha) {
    const long long total = ((long long)d.ty * d.tz * ((d.nx + SX - 1) >> SHX)) << SHT;
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (long long)gridDim.x * blockDim.x) {
        const long long t = e >> SHT;
        const int l = (int)(e & ((1 << SHT) - 1));
        const int kt = (int)(t % d.tz);
        const int jt = (int)((t / d.tz) % d.ty);
        const int it = (int)(t / ((long long)d.tz * d.ty));
        const int c = l & (SZ - 1);
        const int b = (l >> SHZ) & (SY - 1);
        const int a = l >> (SHY + SHZ);
        const int i = (it << SHX) + a, j = (jt << SHY) + b, k = (kt << SHZ) + c;
        float v = 0.0f;
        if (i < d.nx && j < d.ny && k < d.nz) {
            const long long li = ((long long)i * d.ny + j) * d.nz + k;
            v = fmaf(-alpha, __ldcs(g_old + li), __ldcs(g_new + li));
        }
        fused[e] = v;
    }
}

__device__ __forceinline__ float sample_lin(const float* __restrict__ f, const GridDims& d,
                                            float x, float y, float z) {
    float fx = floorf(x), fy = floorf(y), fz = floorf(z);
    int i = (int)fx, j = (int)fy, k = (int)fz;
    float tx = x - fx, ty = y - fy, tz = z - fz;

    if (i < 0) { i = 0; tx = 0.0f; } else if (i > d.nx_1) { i = d.nx_1; tx = 1.0f; }
    if (j < 0) { j = 0; ty = 0.0f; } else if (j > d.ny_1) { j = d.ny_1; ty = 1.0f; }
    if (k < 0) { k = 0; tz = 0.0f; } else if (k > d.nz_1) { k = d.nz_1; tz = 1.0f; }

    const int a = i & (SX - 1), b = j & (SY - 1), c = k & (SZ - 1);
    const long long tid = ((long long)(i >> SHX) * d.ty + (j >> SHY)) * d.tz + (k >> SHZ);
    const float* p = f + (tid << SHT) + (a << (SHY + SHZ)) + (b << SHZ) + c;

    const int di = (a < SX - 1) ? (1 << (SHY + SHZ))
                                : (int)(((long long)d.ty * d.tz << SHT) - (SX - 1) * (1 << (SHY + SHZ)));
    const int dj = (b < SY - 1) ? (1 << SHZ) : ((d.tz << SHT) - (SY - 1) * (1 << SHZ));
    const int dk = (c < SZ - 1) ? 1 : ((1 << SHT) - (SZ - 1));

    const float c000 = __ldg(p),           c001 = __ldg(p + dk);
    const float c010 = __ldg(p + dj),      c011 = __ldg(p + dj + dk);
    const float c100 = __ldg(p + di),      c101 = __ldg(p + di + dk);
    const float c110 = __ldg(p + di + dj), c111 = __ldg(p + di + dj + dk);

    const float e00 = fmaf(tz, c001 - c000, c000);
    const float e01 = fmaf(tz, c011 - c010, c010);
    const float e10 = fmaf(tz, c101 - c100, c100);
    const float e11 = fmaf(tz, c111 - c110, c110);
    const float e0 = fmaf(ty, e01 - e00, e00);
    const float e1 = fmaf(ty, e11 - e10, e10);
    return fmaf(tx, e1 - e0, e0);
}

template<int C>
__global__ __launch_bounds__(128) void k_g2p(const float* __restrict__ par_p,
                                           const float* __restrict__ par_u,
                                           float* __restrict__ out,
                                           const float* __restrict__ field,
                                           GridDims d, long long num,
                                           float inv_ds, float alpha) {
    const long long n = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= num) return;

    const float px = __fmul_rn(__ldcs(par_p + n), inv_ds);
    const float py = __fmul_rn(__ldcs(par_p + num + n), inv_ds);
    const float pz = __fmul_rn(__ldcs(par_p + 2 * num + n), inv_ds);
    const float sx = px - 0.5f, sy = py - 0.5f, sz = pz - 0.5f;

    float v;
    if constexpr (C == 0) v = sample_lin(field, d, px, sy, sz);
    if constexpr (C == 1) v = sample_lin(field, d, sx, py, sz);
    if constexpr (C == 2) v = sample_lin(field, d, sx, sy, pz);
    __stcs(out + C * num + n, fmaf(alpha, __ldcs(par_u + C * num + n), v));
}

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class G2pPicFlip
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> old_u_x,
                   py::array_t<float, py::array::c_style> old_u_y,
                   py::array_t<float, py::array::c_style> old_u_z,
                   py::array_t<float, py::array::c_style> new_u_x,
                   py::array_t<float, py::array::c_style> new_u_y,
                   py::array_t<float, py::array::c_style> new_u_z,
                   float alpha,
                   float len_y)
        {
            auto bp = par_p.request(), bu = par_u.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            auto box = old_u_x.request(), boy = old_u_y.request(), boz = old_u_z.request();
            auto bnx = new_u_x.request(), bny = new_u_y.request(), bnz = new_u_z.request();
            if (box.ndim != 3 || box.shape[0] < 2 || box.shape[1] < 1 || box.shape[2] < 1)
                throw std::runtime_error("old_u_x must have shape (res_x+1, res_y, res_z)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(box.shape[0]) - 1;
            res_y_ = static_cast<int>(box.shape[1]);
            res_z_ = static_cast<int>(box.shape[2]);
            auto check = [](const py::buffer_info &b, int nx, int ny, int nz, const char *msg)
            {
                if (b.ndim != 3 || b.shape[0] != nx || b.shape[1] != ny || b.shape[2] != nz)
                    throw std::runtime_error(msg);
            };
            check(boy, res_x_, res_y_ + 1, res_z_, "old_u_y must have shape (res_x, res_y+1, res_z)");
            check(boz, res_x_, res_y_, res_z_ + 1, "old_u_z must have shape (res_x, res_y, res_z+1)");
            check(bnx, res_x_ + 1, res_y_, res_z_, "new_u_x must have shape (res_x+1, res_y, res_z)");
            check(bny, res_x_, res_y_ + 1, res_z_, "new_u_y must have shape (res_x, res_y+1, res_z)");
            check(bnz, res_x_, res_y_, res_z_ + 1, "new_u_z must have shape (res_x, res_y, res_z+1)");
            alpha_ = alpha;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_old_u_x_, xbytes), "cudaMalloc old_u_x");
            ck(cudaMalloc(&d_old_u_y_, ybytes), "cudaMalloc old_u_y");
            ck(cudaMalloc(&d_old_u_z_, zbytes), "cudaMalloc old_u_z");
            ck(cudaMalloc(&d_new_u_x_, xbytes), "cudaMalloc new_u_x");
            ck(cudaMalloc(&d_new_u_y_, ybytes), "cudaMalloc new_u_y");
            ck(cudaMalloc(&d_new_u_z_, zbytes), "cudaMalloc new_u_z");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_old_u_x_, box.ptr, xbytes, cudaMemcpyHostToDevice), "H2D old_u_x");
            ck(cudaMemcpy(d_old_u_y_, boy.ptr, ybytes, cudaMemcpyHostToDevice), "H2D old_u_y");
            ck(cudaMemcpy(d_old_u_z_, boz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D old_u_z");
            ck(cudaMemcpy(d_new_u_x_, bnx.ptr, xbytes, cudaMemcpyHostToDevice), "H2D new_u_x");
            ck(cudaMemcpy(d_new_u_y_, bny.ptr, ybytes, cudaMemcpyHostToDevice), "H2D new_u_y");
            ck(cudaMemcpy(d_new_u_z_, bnz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D new_u_z");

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
        // array, of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_u)
        {
            auto bo = o_u.request();
            if (bo.ndim != 2 || bo.shape[0] != 3 || bo.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bo.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
        }

        ~G2pPicFlip()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_old_u_x_);
            cudaFree(d_old_u_y_);
            cudaFree(d_old_u_z_);
            cudaFree(d_new_u_x_);
            cudaFree(d_new_u_y_);
            cudaFree(d_new_u_z_);
            cudaFree(d_o_u_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float alpha_ = 0.0f, len_y_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Input device buffers, laid out exactly as the MAC grid arrays:
        // float32, row-major, d_old_u_x_ / d_new_u_x_ (res_x+1, res_y, res_z),
        // d_old_u_y_ / d_new_u_y_ (res_x, res_y+1, res_z), d_old_u_z_ /
        // d_new_u_z_ (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_old_u_x_ = nullptr;
        float *d_old_u_y_ = nullptr;
        float *d_old_u_z_ = nullptr;
        float *d_new_u_x_ = nullptr;
        float *d_new_u_y_ = nullptr;
        float *d_new_u_z_ = nullptr;

        // Output device buffer, laid out exactly as o_u: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_u_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            inv_ds_ = (float)res_y_ / len_y_;
            const int dims[3][3] = {{res_x_ + 1, res_y_, res_z_},
                                    {res_x_, res_y_ + 1, res_z_},
                                    {res_x_, res_y_, res_z_ + 1}};
            size_t scratch_count = 0;
            for (int f = 0; f < 3; ++f)
            {
                GridDims &g = gd_[f];
                g.nx = dims[f][0]; g.ny = dims[f][1]; g.nz = dims[f][2];
                g.nx_1 = g.nx - 2; g.ny_1 = g.ny - 2; g.nz_1 = g.nz - 2;
                g.ty = (g.ny + SY - 1) >> SHY;
                g.tz = (g.nz + SZ - 1) >> SHZ;
                const size_t tiles = (size_t)((g.nx + SX - 1) >> SHX) * g.ty * g.tz;
                if (scratch_count < (tiles << SHT)) scratch_count = tiles << SHT;
            }
            ck(cudaMalloc(&d_fused_, sizeof(float) * scratch_count), "cudaMalloc fused");
        }

        void compute()
        {
            const float *const old_f[3] = {d_old_u_x_, d_old_u_y_, d_old_u_z_};
            const float *const new_f[3] = {d_new_u_x_, d_new_u_y_, d_new_u_z_};
            const int n = num_particles_;
            for (int f = 0; f < 3; ++f)
            {
                const GridDims &g = gd_[f];
                const size_t tiles = (size_t)((g.nx + SX - 1) >> SHX) * g.ty * g.tz;
                const size_t elems = tiles << SHT;
                const int blocks = (int)std::min<size_t>((elems + 255) / 256, 65535u * 8);
                k_fuse_swizzle<<<blocks, 256>>>(d_fused_, new_f[f], old_f[f], g, alpha_);
                if (n <= 0) continue;
                const int block = 128;
                const int grid = (int)(((long long)n + block - 1) / block);
                if (f == 0) k_g2p<0><<<grid, block>>>(d_par_p_, d_par_u_, d_o_u_, d_fused_,
                                                       g, (long long)n, inv_ds_, alpha_);
                if (f == 1) k_g2p<1><<<grid, block>>>(d_par_p_, d_par_u_, d_o_u_, d_fused_,
                                                       g, (long long)n, inv_ds_, alpha_);
                if (f == 2) k_g2p<2><<<grid, block>>>(d_par_p_, d_par_u_, d_o_u_, d_fused_,
                                                       g, (long long)n, inv_ds_, alpha_);
            }
        }

        void release()
        {
            cudaFree(d_fused_);
            d_fused_ = nullptr;
        }

        float inv_ds_ = 0.0f;
        GridDims gd_[3] = {};
        float *d_fused_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(g2p_pic_flip_ref, m)
{
    m.doc() = "pybind11 + CUDA: grid-to-particle transfer from a MAC grid";

    py::class_<ref_impl::G2pPicFlip>(m, "G2pPicFlip")
        .def(py::init<>())
        .def("input", &ref_impl::G2pPicFlip::input,
             py::arg("par_p"), py::arg("par_u"),
             py::arg("old_u_x"), py::arg("old_u_y"), py::arg("old_u_z"),
             py::arg("new_u_x"), py::arg("new_u_y"), py::arg("new_u_z"),
             py::arg("alpha"), py::arg("len_y"),
             "Input the particle positions par_p and pre-update velocities "
             "par_u, the MAC grids before and after the grid update, the "
             "PIC/FLIP blend alpha and len_y (ds = len_y / res_y), copy the "
             "arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::G2pPicFlip::exec,
             "Run the grid-to-particle transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::G2pPicFlip::output,
             py::arg("o_u"),
             "Output the updated particle velocities back into a numpy array.");
}
