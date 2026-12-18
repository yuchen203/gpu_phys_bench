#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

// Thread block: z (fastest in memory) along x-threads for coalescing.
constexpr int BX = 32, BY = 4, BZ = 4;

// A field's extents, and the upper clamp bound dim-1-1e-4 of each axis.
struct FieldDims
{
    int nx, ny, nz;
    float cx, cy, cz;
};

static FieldDims make_dims(int nx, int ny, int nz)
{
    return FieldDims{nx, ny, nz, (float)(nx - 1) - 1e-4f, (float)(ny - 1) - 1e-4f,
                     (float)(nz - 1) - 1e-4f};
}

// Trilinear blend of the 8 samples of cell (i0, j0, k0) with fractions (tx, ty, tz).
__device__ __forceinline__ float interpolate_cell(const float *__restrict__ f,
    int ny, int nz, int i0, int j0, int k0, float tx, float ty, float tz)
{
    const float *p0 = f + ((i0 * ny + j0) * nz + k0);
    const float *p1 = p0 + nz, *p2 = p0 + ny * nz, *p3 = p2 + nz;
    float c000 = p0[0], c001 = p0[1];
    float c010 = p1[0], c011 = p1[1];
    float c100 = p2[0], c101 = p2[1];
    float c110 = p3[0], c111 = p3[1];

    float c00 = c000 * (1.f - tx) + c100 * tx;
    float c10 = c010 * (1.f - tx) + c110 * tx;
    float c01 = c001 * (1.f - tx) + c101 * tx;
    float c11 = c011 * (1.f - tx) + c111 * tx;

    float c0 = c00 * (1.f - ty) + c10 * ty;
    float c1 = c01 * (1.f - ty) + c11 * ty;

    return c0 * (1.f - tz) + c1 * tz;
}

// Linear interpolation at index-space point p, clamped to [1e-4, dim-1-1e-4].
__device__ __forceinline__ float trilerp(const float *__restrict__ f,
    FieldDims d, float px, float py, float pz)
{
    px = fminf(fmaxf(px, 1e-4f), d.cx);
    py = fminf(fmaxf(py, 1e-4f), d.cy);
    pz = fminf(fmaxf(pz, 1e-4f), d.cz);
    int i = (int)px, j = (int)py, k = (int)pz;
    return interpolate_cell(f, d.ny, d.nz, i, j, k, px-i, py-j, pz-k);
}

// As trilerp, also returning the min and max of the 8 values read.
__device__ __forceinline__ float trilerp_mm(const float *__restrict__ f,
                                            FieldDims d, float px, float py,
                                            float pz, float &omn, float &omx)
{
    const int ny = d.ny, nz = d.nz;
    px = fminf(fmaxf(px, 1e-4f), d.cx);
    py = fminf(fmaxf(py, 1e-4f), d.cy);
    pz = fminf(fmaxf(pz, 1e-4f), d.cz);
    int i0 = (int)px, j0 = (int)py, k0 = (int)pz;
    float tx = px - (float)i0, ty = py - (float)j0, tz = pz - (float)k0;
    const float *p0 = f + ((i0 * ny + j0) * nz + k0);
    const float *p1 = p0 + nz, *p2 = p0 + ny * nz, *p3 = p2 + nz;
    float c000 = p0[0], c001 = p0[1];
    float c010 = p1[0], c011 = p1[1];
    float c100 = p2[0], c101 = p2[1];
    float c110 = p3[0], c111 = p3[1];

    omn = fminf(fminf(fminf(c000, c100), fminf(c010, c110)),
                fminf(fminf(c001, c101), fminf(c011, c111)));
    omx = fmaxf(fmaxf(fmaxf(c000, c100), fmaxf(c010, c110)),
                fmaxf(fmaxf(c001, c101), fmaxf(c011, c111)));
    float c00 = c000 * (1.f - tx) + c100 * tx, c10 = c010 * (1.f - tx) + c110 * tx;
    float c01 = c001 * (1.f - tx) + c101 * tx, c11 = c011 * (1.f - tx) + c111 * tx;
    float c0 = c00 * (1.f - ty) + c10 * ty, c1 = c01 * (1.f - ty) + c11 * ty;
    return c0 * (1.f - tz) + c1 * tz;
}

// Velocity component `field` sampled at the face position of sample (i, j, k)
// of component `component`, for a sample whose stencil is known to lie inside
// the field (no clamping). The query point sits at a fixed offset of -1/2, 0 or
// +1/2 from the sample index on each axis, so the cell and the weights are
// compile-time constants. On an axis with offset 0 the fraction is 0, and the
// lerp a*(1-0) + b*0 returns a exactly for finite b, so that axis's second
// sample is not loaded: the result is bit-identical to trilerp at that point.
template <int component, int field>
__device__ __forceinline__ float initial_sample(
    const float *__restrict__ f, FieldDims d, int i, int j, int k)
{
    constexpr float ox = (component == 0 ? 0.f : .5f) - (field == 0 ? 0.f : .5f);
    constexpr float oy = (component == 1 ? 0.f : .5f) - (field == 1 ? 0.f : .5f);
    constexpr float oz = (component == 2 ? 0.f : .5f) - (field == 2 ? 0.f : .5f);
    constexpr int ix = ox < 0 ? -1 : 0, iy = oy < 0 ? -1 : 0, iz = oz < 0 ? -1 : 0;
    constexpr float tx = ox - ix, ty = oy - iy, tz = oz - iz;
    const int sy = d.nz, sx = d.ny * d.nz;
    const float *p = f + ((i + ix) * d.ny + (j + iy)) * d.nz + (k + iz);
    // Same operation order as interpolate_cell: x, then y, then z.
    auto lx = [&](int b, int c) {
        const float *q = p + b * sy + c;
        if constexpr (tx == 0.f) return q[0];
        else return q[0] * (1.f - tx) + q[sx] * tx;
    };
    auto ly = [&](int c) {
        if constexpr (ty == 0.f) return lx(0, c);
        else return lx(0, c) * (1.f - ty) + lx(1, c) * ty;
    };
    if constexpr (tz == 0.f) return ly(0);
    else return ly(0) * (1.f - tz) + ly(1) * tz;
}

// The MAC velocity at grid-unit point (gx, gy, gz).
__device__ __forceinline__ void sample_velocity(
    const float *ux, FieldDims du, const float *uy, FieldDims dv,
    const float *uz, FieldDims dw, float gx, float gy, float gz, float &ovx,
    float &ovy, float &ovz)
{
    ovx = trilerp(ux, du, gx, gy - 0.5f, gz - 0.5f);
    ovy = trilerp(uy, dv, gx - 0.5f, gy, gz - 0.5f);
    ovz = trilerp(uz, dw, gx - 0.5f, gy - 0.5f, gz);
}

// k1 = u(x) at the face position of sample (i, j, k) of `component`.
template <int component>
__device__ __forceinline__ void velocity_at_sample(
    const float *ux, FieldDims du, const float *uy, FieldDims dv,
    const float *uz, FieldDims dw, int i, int j, int k,
    float gx, float gy, float gz, float &k1x, float &k1y, float &k1z)
{
    // Interior samples: every stencil is inside its field without clamping.
    if (i > 0 && i < dv.nx - 1 && j > 0 && j < du.ny - 1 && k > 0 && k < du.nz - 1)
    {
        k1x = initial_sample<component, 0>(ux, du, i, j, k);
        k1y = initial_sample<component, 1>(uy, dv, i, j, k);
        k1z = initial_sample<component, 2>(uz, dw, i, j, k);
    }
    else
        sample_velocity(ux, du, uy, dv, uz, dw, gx, gy, gz, k1x, k1y, k1z);
}

// Step (1) for one sample of one component: RK2 backward trace, then
// q_hat = interp(q_old, x_back).
template <int component>
__device__ __forceinline__ void mc_hat_one(
    const float *ux, FieldDims du, const float *uy, FieldDims dv,
    const float *uz, FieldDims dw, const float *q, FieldDims dq, float *hat,
    int i, int j, int k, float offx, float offy, float offz, float hds)
{
    if (i >= dq.nx || j >= dq.ny || k >= dq.nz) return;
    float gx = (float)i + offx, gy = (float)j + offy, gz = (float)k + offz;
    float k1x, k1y, k1z, k2x, k2y, k2z;
    velocity_at_sample<component>(ux, du, uy, dv, uz, dw, i, j, k, gx, gy, gz, k1x, k1y, k1z);
    sample_velocity(ux, du, uy, dv, uz, dw,
                    gx - .5f * hds * k1x, gy - .5f * hds * k1y,
                    gz - .5f * hds * k1z, k2x, k2y, k2z);
    float lo, hi;
    hat[(i * dq.ny + j) * dq.nz + k] =
        trilerp_mm(q, dq, gx - hds * k2x - offx,
                   gy - hds * k2y - offy, gz - hds * k2z - offz, lo, hi);
}

// Steps (2) and (3) for one sample of one component: RK2 forward trace,
// q_tilde = interp(q_hat, x_fwd), the correction and the limiter. q_hat(x)
// and [lo, hi] are recomputed from the backward trace (cheaper than storing
// and reloading the bounds).
template <int component>
__device__ __forceinline__ void mc_fix_one(
    const float *ux, FieldDims du, const float *uy, FieldDims dv,
    const float *uz, FieldDims dw, const float *q, const float *hat,
    FieldDims dq, float *out,
    int i, int j, int k, float offx, float offy, float offz, float hds)
{
    if (i >= dq.nx || j >= dq.ny || k >= dq.nz) return;
    float gx = (float)i + offx, gy = (float)j + offy, gz = (float)k + offz;
    int o = (i * dq.ny + j) * dq.nz + k;
    float k1x, k1y, k1z, k2x, k2y, k2z;
    velocity_at_sample<component>(ux, du, uy, dv, uz, dw, i, j, k, gx, gy, gz, k1x, k1y, k1z);
    sample_velocity(ux, du, uy, dv, uz, dw,
                    gx + 0.5f * hds * k1x, gy + 0.5f * hds * k1y,
                    gz + 0.5f * hds * k1z, k2x, k2y, k2z);
    float tilde = trilerp(hat, dq,
                          gx + hds * k2x - offx, gy + hds * k2y - offy,
                          gz + hds * k2z - offz);
    sample_velocity(ux, du, uy, dv, uz, dw,
                    gx - 0.5f * hds * k1x, gy - 0.5f * hds * k1y,
                    gz - 0.5f * hds * k1z, k2x, k2y, k2z);
    float lo, hi;
    float h = trilerp_mm(q, dq,
                         gx - hds * k2x - offx, gy - hds * k2y - offy,
                         gz - hds * k2z - offz, lo, hi);
    float v = h + 0.5f * (q[o] - tilde);
    if (v < lo || v > hi) v = h;
    out[o] = v;
}

// One thread per (i, j, k) of the union of the three staggered extents; each
// thread handles the samples of all three components at that index.
__global__ __launch_bounds__(BX * BY * BZ, 2) void mc_hat_kernel(
    const float *__restrict__ ux, FieldDims du,
    const float *__restrict__ uy, FieldDims dv,
    const float *__restrict__ uz, FieldDims dw,
    float *__restrict__ hx, float *__restrict__ hy, float *__restrict__ hz,
    float hds)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    mc_hat_one<0>(ux, du, uy, dv, uz, dw, ux, du, hx, i, j, k, 0.f, .5f, .5f, hds);
    mc_hat_one<1>(ux, du, uy, dv, uz, dw, uy, dv, hy, i, j, k, .5f, 0.f, .5f, hds);
    mc_hat_one<2>(ux, du, uy, dv, uz, dw, uz, dw, hz, i, j, k, .5f, .5f, 0.f, hds);
}

__global__ __launch_bounds__(BX * BY * BZ, 2) void mc_fix_kernel(
    const float *__restrict__ ux, FieldDims du,
    const float *__restrict__ uy, FieldDims dv,
    const float *__restrict__ uz, FieldDims dw,
    const float *__restrict__ hx, const float *__restrict__ hy,
    const float *__restrict__ hz,
    float *__restrict__ ox, float *__restrict__ oy, float *__restrict__ oz,
    float hds)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    mc_fix_one<0>(ux, du, uy, dv, uz, dw, ux, hx, du, ox, i, j, k, 0.f, .5f, .5f, hds);
    mc_fix_one<1>(ux, du, uy, dv, uz, dw, uy, hy, dv, oy, i, j, k, .5f, 0.f, .5f, hds);
    mc_fix_one<2>(ux, du, uy, dv, uz, dw, uz, hz, dw, oz, i, j, k, .5f, .5f, 0.f, hds);
}

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class AdvectMc
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields, keep the timestep dt and the physical y-length len_y
        // (ds = len_y/res_y), copy each field into a device buffer of the same
        // layout, allocate a device buffer for each output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float dt,
                   float len_y)
        {
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bx.ndim != 3 || bx.shape[0] < 2 || bx.shape[1] < 1 || bx.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            dt_ = dt;
            len_y_ = len_y;

            const size_t bytes_x = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t bytes_y = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t bytes_z = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_u_x_, bytes_x), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, bytes_y), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, bytes_z), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_x_, bytes_x), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, bytes_y), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, bytes_z), "cudaMalloc o_z");
            ck(cudaMemcpy(d_u_x_, bx.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D u_z");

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

        // (3) output: copy the output device buffers into the provided numpy
        // arrays (same staggered shapes as the inputs).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_y,
                    py::array_t<float, py::array::c_style> o_z)
        {
            auto bx = o_x.request(), by = o_y.request(), bz = o_z.request();
            if (bx.ndim != 3 || bx.shape[0] != res_x_ + 1 || bx.shape[1] != res_y_ ||
                bx.shape[2] != res_z_)
                throw std::runtime_error("o_x must have shape (res_x+1, res_y, res_z)");
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("o_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("o_z must have shape (res_x, res_y, res_z+1)");
            const size_t bytes_x = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t bytes_y = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t bytes_z = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMemcpy(bx.ptr, d_o_x_, bytes_x, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(by.ptr, d_o_y_, bytes_y, cudaMemcpyDeviceToHost), "D2H o_y");
            ck(cudaMemcpy(bz.ptr, d_o_z_, bytes_z, cudaMemcpyDeviceToHost), "D2H o_z");
        }

        ~AdvectMc()
        {
            release();
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float dt_ = 0.0f, len_y_ = 0.0f;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // row-major, shapes (res_x+1, res_y, res_z), (res_x, res_y+1, res_z)
        // and (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, the same shapes as u_x, u_y and u_z. compute() writes the
        // result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            du_ = make_dims(res_x_ + 1, res_y_, res_z_);
            dv_ = make_dims(res_x_, res_y_ + 1, res_z_);
            dw_ = make_dims(res_x_, res_y_, res_z_ + 1);
            const size_t bx = (size_t)du_.nx * du_.ny * du_.nz * sizeof(float);
            const size_t by = (size_t)dv_.nx * dv_.ny * dv_.nz * sizeof(float);
            const size_t bz = (size_t)dw_.nx * dw_.ny * dw_.nz * sizeof(float);
            ck(cudaMalloc(&d_hx_, bx), "cudaMalloc hat x");
            ck(cudaMalloc(&d_hy_, by), "cudaMalloc hat y");
            ck(cudaMalloc(&d_hz_, bz), "cudaMalloc hat z");
        }

        void compute()
        {
            const float ds = len_y_ / (float)res_y_;
            const float hds = dt_ / ds;

            // Cover the union of the three staggered extents.
            dim3 block(BX, BY, BZ);
            dim3 grid((res_z_ + 1 + BX - 1) / BX, (res_y_ + 1 + BY - 1) / BY,
                      (res_x_ + 1 + BZ - 1) / BZ);
            mc_hat_kernel<<<grid, block>>>(d_u_x_, du_, d_u_y_, dv_, d_u_z_, dw_,
                                           d_hx_, d_hy_, d_hz_, hds);
            mc_fix_kernel<<<grid, block>>>(d_u_x_, du_, d_u_y_, dv_, d_u_z_, dw_,
                                           d_hx_, d_hy_, d_hz_,
                                           d_o_x_, d_o_y_, d_o_z_, hds);
        }

        void release()
        {
            for (float **q : {&d_hx_, &d_hy_, &d_hz_})
            {
                cudaFree(*q);
                *q = nullptr;
            }
        }

        FieldDims du_{}, dv_{}, dw_{};
        // q_hat, one field per component, with that component's shape.
        float *d_hx_ = nullptr, *d_hy_ = nullptr, *d_hz_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(advect_mc_ref, m)
{
    m.doc() = "pybind11 + CUDA: MacCormack semi-Lagrangian MAC-grid advection";

    py::class_<ref_impl::AdvectMc>(m, "AdvectMc")
        .def(py::init<>())
        .def("input", &ref_impl::AdvectMc::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("dt"), py::arg("len_y"),
             "Input the MAC velocity u_x, u_y, u_z fields and the scalars dt "
             "and len_y (ds = len_y / res_y), copy the arrays to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::AdvectMc::exec,
             "Run the MacCormack advection on the GPU and return the GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::AdvectMc::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the advected u_x, u_y, u_z fields back into numpy arrays.");
}
