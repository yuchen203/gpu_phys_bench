#include <climits>
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

// The particles' stencils usually cover only part of the grid, so compute()
// first finds the bounding box of the stencil cells (k_bbox), then packs the
// three velocity components of that box into one interleaved float4 array
// that usually stays in L2 (k_pack_box), and finally evaluates the gradient
// with three lanes per particle (k_grad). k_grad is bound by the number of L2
// requests its random stencil gathers make, which the layout keeps low.

static const int kBlock = 256;
static const int kGradBlock = 128;

// Particle position along one axis in grid units.
__device__ __forceinline__ float grid_position(float p, float inv_ds) { return p * inv_ds; }

__global__ void k_bb_init(int* __restrict__ bb, int rx, int ry, int rz) {
    bb[0] = rx; bb[1] = ry; bb[2] = rz;
    bb[3] = -1; bb[4] = -1; bb[5] = -1;
}

// bb[0..2] / bb[3..5]: smallest / largest stencil base cell over all particles.
__global__ void k_bbox(const float* __restrict__ par_p, int n, float inv_ds, int* __restrict__ bb) {
    int lo[3] = {INT_MAX, INT_MAX, INT_MAX};
    int hi[3] = {INT_MIN, INT_MIN, INT_MIN};
    const int stride = gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int cell = (int)floorf(grid_position(__ldcs(par_p + (long long)c * n + i), inv_ds) - 1.0f);
            lo[c] = min(lo[c], cell);
            hi[c] = max(hi[c], cell);
        }
    }
    __shared__ int slo[3][32], shi[3][32];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            lo[c] = min(lo[c], __shfl_down_sync(0xffffffffu, lo[c], o));
            hi[c] = max(hi[c], __shfl_down_sync(0xffffffffu, hi[c], o));
        }
        if ((threadIdx.x & 31) == 0) {
            slo[c][threadIdx.x >> 5] = lo[c];
            shi[c][threadIdx.x >> 5] = hi[c];
        }
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        const int c = threadIdx.x;
        int l = INT_MAX, h = INT_MIN;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) {
            l = min(l, slo[c][w]);
            h = max(h, shi[c][w]);
        }
        atomicMin(&bb[c], l);
        atomicMax(&bb[3 + c], h);
    }
}

// The packed box: origin (x0, y0, z0) and extent (nx, ny, nz) covering cells
// base .. base+2 of every particle.
__device__ __forceinline__ void box_of(const int* __restrict__ bb, int& x0, int& y0, int& z0,
                                       int& nx, int& ny, int& nz) {
    x0 = bb[0]; y0 = bb[1]; z0 = bb[2];
    nx = bb[3] - bb[0] + 3; ny = bb[4] - bb[1] + 3; nz = bb[5] - bb[2] + 3;
}

// pack[(lx * ny + ly) * nz + lz] = (u_x, u_y, u_z, 0) at cell (x0+lx, y0+ly, z0+lz).
template<typename Index>
__global__ void k_pack_box(const int* __restrict__ bb, const float* __restrict__ ux,
                           const float* __restrict__ uy, const float* __restrict__ uz,
                           int ry, int rz, float4* __restrict__ pack) {
    int x0, y0, z0, nx, ny, nz;
    box_of(bb, x0, y0, z0, nx, ny, nz);
    const Index total = (Index)nx * ny * nz;
    const Index stride = (Index)gridDim.x * blockDim.x;
    for (Index q = (Index)blockIdx.x * blockDim.x + threadIdx.x; q < total; q += stride) {
        const int lz = (int)(q % nz), ly = (int)((q / nz) % ny), lx = (int)(q / ((Index)nz * ny));
        const Index c = ((Index)(x0 + lx) * ry + (y0 + ly)) * rz + (z0 + lz);
        pack[q] = make_float4(ux[c], uy[c], uz[c], 0.f);
    }
}

// One-dimensional quadratic B-spline weight N(u) and derivative N'(u) of
// stencil cell base + k, with s = x_g - base - 0.5 in [0.5, 1.5) and u = s - k.
__device__ __forceinline__ void bspline(float s, int k, float& w, float& dw) {
    if (k == 0) {        // u = s in [0.5, 1.5)
        w = 0.5f * (1.5f - s) * (1.5f - s);
        dw = s - 1.5f;
    } else if (k == 1) { // u = s - 1 in [-0.5, 0.5)
        w = 0.75f - (s - 1.0f) * (s - 1.0f);
        dw = -2.0f * (s - 1.0f);
    } else {             // u = s - 2 in [-1.5, -0.5)
        w = 0.5f * (s - 0.5f) * (s - 0.5f);
        dw = s - 0.5f;
    }
}

// Groups of three lanes per particle (lanes 30 and 31 of each warp idle):
// lane k of a group handles the stencil cells base_z + k, so one warp load
// instruction fetches a whole z column of a particle as 48 contiguous bytes.
// The three partial gradients are then summed across the group.
static const int kParticlesPerWarp = 10;

template<typename Index>
__global__ __launch_bounds__(kGradBlock) void k_grad(
    const float* __restrict__ par_p, const float4* __restrict__ pack, const int* __restrict__ bb,
    int n, float inv_ds, float* __restrict__ out) {
    int x0, y0, z0, bnx, bny, bnz;
    box_of(bb, x0, y0, z0, bnx, bny, bnz);
    const int lane = threadIdx.x & 31;
    const int k = lane % 3;
    const Index warp = ((Index)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const Index i = warp * kParticlesPerWarp + lane / 3;
    const bool active = lane < 3 * kParticlesPerWarp && i < n;
    const Index ip = active ? i : 0;

    const float gx = grid_position(__ldg(par_p + ip), inv_ds);
    const float gy = grid_position(__ldg(par_p + n + ip), inv_ds);
    const float gz = grid_position(__ldg(par_p + 2 * (Index)n + ip), inv_ds);
    const int bx = (int)floorf(gx - 1.0f);
    const int by = (int)floorf(gy - 1.0f);
    const int bz = (int)floorf(gz - 1.0f);
    const float sx = gx - (float)bx - 0.5f, sy = gy - (float)by - 0.5f;

    float wx[3], wy[3], dwx[3], dwy[3], wz, dwz;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        bspline(sx, c, wx[c], dwx[c]);
        bspline(sy, c, wy[c], dwy[c]);
    }
    bspline(gz - (float)bz - 0.5f, k, wz, dwz);

    const Index rowstride = (Index)bny * bnz;
    const Index base = ((Index)(bx - x0) * bny + (by - y0)) * bnz + (bz - z0) + k;

    // Per lane: A = sum_ab v * dwx wy, B = sum_ab v * wx dwy, C = sum_ab v * wx wy,
    // for the lane's z cell; the z weight is applied at the end.
    float3 A = make_float3(0.f, 0.f, 0.f), Bv = A, C = A;
    if (active) {
#pragma unroll
        for (int a = 0; a < 3; ++a) {
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const float4 v = __ldg(pack + base + a * rowstride + (Index)b * bnz);
                const float p = dwx[a] * wy[b], q = wx[a] * dwy[b], r = wx[a] * wy[b];
                A.x = fmaf(v.x, p, A.x); A.y = fmaf(v.y, p, A.y); A.z = fmaf(v.z, p, A.z);
                Bv.x = fmaf(v.x, q, Bv.x); Bv.y = fmaf(v.y, q, Bv.y); Bv.z = fmaf(v.z, q, Bv.z);
                C.x = fmaf(v.x, r, C.x); C.y = fmaf(v.y, r, C.y); C.z = fmaf(v.z, r, C.z);
            }
        }
    }
    float G[9] = {A.x * wz, Bv.x * wz, C.x * dwz,
                  A.y * wz, Bv.y * wz, C.y * dwz,
                  A.z * wz, Bv.z * wz, C.z * dwz};
    const int g0 = lane - k;
    const int l1 = g0 + (k + 1) % 3, l2 = g0 + (k + 2) % 3;
#pragma unroll
    for (int q = 0; q < 9; ++q)
        G[q] += __shfl_sync(0xffffffffu, G[q], l1) + __shfl_sync(0xffffffffu, G[q], l2);
    if (active) {
#pragma unroll
        for (int q = 0; q < 3; ++q)
            __stcs(out + (Index)(3 * k + q) * n + i, G[3 * k + q] * inv_ds);
    }
}

namespace ref_impl
{

    // Evaluates the velocity gradient at every particle from a cell-centered
    // grid velocity field, using a quadratic B-spline kernel -- the gradient
    // half of an MPM transfer. The kernel, its derivative and the gradient
    // formula are specified in the task description; this block only pins the
    // array formats.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32, C-contiguous and of shape (3, num_particles), so a
    // component runs contiguously over particles. Row 0 is the x component,
    // row 1 y, row 2 z. The particle count is inferred from the shape.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //
    // u_x, u_y, u_z are float32, each of shape (res_x, res_y, res_z), all
    // sampled at the cell centres (i + 0.5, j + 0.5, k + 0.5) in grid units.
    // The cell resolution is inferred from those shapes; the three arrays
    // must agree. Dividing a position by ds = len_y / res_y puts it in grid
    // units, from which the base cell of a particle's 3x3x3 stencil is
    // floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of shape (9, num_particles): row 3*a + b holds
    // G[a][b] = d(v_a)/d(x_b), a and b running over x, y, z, in physical
    // units. Nothing is written to disk: the caller supplies the destination
    // array and output() fills it.
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class VelocityGradientMpm
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y)
        {
            auto bp = par_p.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bx.ndim != 3)
                throw std::runtime_error("u_x must have shape (res_x, res_y, res_z)");
            if (bx.shape[0] < 3 || bx.shape[1] < 3 || bx.shape[2] < 3)
                throw std::runtime_error("grid must be at least 3 cells on every axis");
            if (by.ndim != 3 || by.shape != bx.shape)
                throw std::runtime_error("u_y must have shape (res_x, res_y, res_z)");
            if (bz.ndim != 3 || bz.shape != bx.shape)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z)");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(bx.shape[0]);
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_u_x_, gbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, gbytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, gbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_grad_, 9 * pbytes), "cudaMalloc o_grad");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_u_x_, bx.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_z");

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
        // array of shape (9, num_particles).
        void output(py::array_t<float, py::array::c_style> o_grad)
        {
            auto bg = o_grad.request();
            if (bg.ndim != 2 || bg.shape[0] != 9 || bg.shape[1] != num_particles_)
                throw std::runtime_error("o_grad must have shape (9, num_particles)");
            ck(cudaMemcpy(bg.ptr, d_o_grad_, sizeof(float) * 9 * num_particles_,
                          cudaMemcpyDeviceToHost),
               "D2H o_grad");
        }

        ~VelocityGradientMpm()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_grad_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0; // inferred from u_x's shape
        size_t num_cells_ = 0;                  // res_x * res_y * res_z
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffer, laid out exactly as o_grad: float32,
        // (9, num_particles), row-major. compute() writes the result here.
        float *d_o_grad_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            inv_ds_ = (float)res_y_ / len_y_;
            // Worst case: the box is the whole grid.
            ck(cudaMalloc(&d_pack_, sizeof(float4) * num_cells_), "cudaMalloc pack");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(int)), "cudaMalloc bb");
        }

        void compute()
        {
            if (num_particles_ == 0)
                return;
            k_bb_init<<<1, 1>>>(d_bb_, res_x_, res_y_, res_z_);
            k_bbox<<<1024, kBlock>>>(d_par_p_, num_particles_, inv_ds_, d_bb_);
            if (num_cells_ <= (size_t)INT_MAX / 3 && (size_t)num_particles_ <= (size_t)INT_MAX / 9)
                run<int>();
            else
                run<long long>();
        }

        void release()
        {
            cudaFree(d_pack_);
            cudaFree(d_bb_);
        }

        template<typename Index> void run()
        {
            k_pack_box<Index><<<2048, kBlock>>>(d_bb_, d_u_x_, d_u_y_, d_u_z_, res_y_, res_z_, d_pack_);
            const long long warps = ((long long)num_particles_ + kParticlesPerWarp - 1) / kParticlesPerWarp;
            k_grad<Index><<<(unsigned)((warps * 32 + kGradBlock - 1) / kGradBlock), kGradBlock>>>(
                d_par_p_, d_pack_, d_bb_, num_particles_, inv_ds_, d_o_grad_);
        }

        float inv_ds_ = 0.0f; // 1 / ds = res_y / len_y
        float4 *d_pack_ = nullptr; // the packed box, interleaved (u_x, u_y, u_z, 0)
        int *d_bb_ = nullptr;      // the stencil bounding box, see k_bbox
    };

} // namespace ref_impl

PYBIND11_MODULE(velocity_gradient_mpm_ref, m)
{
    m.doc() = "pybind11 + CUDA: quadratic B-spline velocity gradient at particles";

    py::class_<ref_impl::VelocityGradientMpm>(m, "VelocityGradientMpm")
        .def(py::init<>())
        .def("input", &ref_impl::VelocityGradientMpm::input,
             py::arg("par_p"),
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"),
             "Input the particle positions par_p and the cell-centered "
             "velocity field u_x, u_y, u_z and len_y (ds = len_y / res_y), "
             "copy the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::VelocityGradientMpm::exec,
             "Evaluate the velocity gradient at every particle on the GPU and "
             "return the GPU time in milliseconds (measured with CUDA "
             "events around compute()).")
        .def("output", &ref_impl::VelocityGradientMpm::output,
             py::arg("o_grad"),
             "Output the per-particle velocity gradients, shape "
             "(9, num_particles) with row 3*a+b holding d(v_a)/d(x_b), back "
             "into a numpy array.");
}
