#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // One pass: each thread gathers the 19-cell D3Q19 neighbourhood of VEC
    // consecutive z cells into registers (five z-rows of VEC + 2 values for
    // the face/zx/zy neighbours, four rows of VEC for the xy edges), forms the
    // Laplacian and the gradient from the same differences, and writes
    // F = mu * grad phi. Neighbouring rows are shared through L1/L2, so DRAM
    // sees phi read about once and F written once.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    constexpr int VEC = 2;   // z cells per thread
    constexpr int TB = 512;  // threads per block, k_rowblock
    constexpr int BZ = 256;  // threads along z per block, k_ypair
    constexpr int BY = 2;    // rows of y per block, k_ypair
    constexpr int MINB = 2;  // resident blocks per SM, k_ypair
    static_assert(VEC == 2, "k_ypair stores the force as float2");

    struct D { int nx, ny, nz; };

    __device__ __forceinline__ size_t lin(int i, int j, int k, D d)
    {
        return ((size_t)i * d.ny + j) * d.nz + k;
    }
    // Periodic wrap of a coordinate at most one period outside [0, n).
    __device__ __forceinline__ int wrap(int a, int n)
    {
        return a < 0 ? a + n : (a >= n ? a - n : a);
    }

    // F = mu * grad phi from lap = sum w_i (phi_i - phi) and
    // (gx, gy, gz) = sum w_i c_i (phi_i - phi).
    __device__ __forceinline__ float3 force(float p, float lap, float gx, float gy,
                                            float gz, float beta, float kappa)
    {
        float mu = 4.f * beta * p * (p - 1.f) * (p - 0.5f) - kappa * (6.f * lap);
        gx *= 3.f; gy *= 3.f; gz *= 3.f;
        return make_float3(mu * gx, mu * gy, mu * gz);
    }

    // The 18 non-zero D3Q19 directions for cell t of a thread: rc/rxm/rxp/
    // rym/ryp are the z-rows at (x, y), (x-1, y), (x+1, y), (x, y-1),
    // (x, y+1) holding z = k0-1 .. k0+VEC; dmm/dmp/dpm/dpp the rows at
    // (x-1, y-1), (x-1, y+1), (x+1, y-1), (x+1, y+1) holding z = k0 .. k0+VEC-1.
    // ACC(value, weight, cx, cy, cz) is defined at each use.
#define STENCIL(t, rc, rxm, rxp, rym, ryp, dmm, dmp, dpm, dpp)                 \
    ACC(rc[t],      W1,  0,  0, -1)                                            \
    ACC(rc[t + 2],  W1,  0,  0,  1)                                            \
    ACC(rxm[t + 1], W1, -1,  0,  0)                                            \
    ACC(rxp[t + 1], W1,  1,  0,  0)                                            \
    ACC(rym[t + 1], W1,  0, -1,  0)                                            \
    ACC(ryp[t + 1], W1,  0,  1,  0)                                            \
    ACC(rxm[t],     W2, -1,  0, -1)                                            \
    ACC(rxm[t + 2], W2, -1,  0,  1)                                            \
    ACC(rxp[t],     W2,  1,  0, -1)                                            \
    ACC(rxp[t + 2], W2,  1,  0,  1)                                            \
    ACC(rym[t],     W2,  0, -1, -1)                                            \
    ACC(rym[t + 2], W2,  0, -1,  1)                                            \
    ACC(ryp[t],     W2,  0,  1, -1)                                            \
    ACC(ryp[t + 2], W2,  0,  1,  1)                                            \
    ACC(dmm[t],     W2, -1, -1,  0)                                            \
    ACC(dmp[t],     W2, -1,  1,  0)                                            \
    ACC(dpm[t],     W2,  1, -1,  0)                                            \
    ACC(dpp[t],     W2,  1,  1,  0)

    // Any res_z: VEC consecutive z cells per thread, one row per block.
    __global__ void k_rowblock(const float *__restrict__ phi, D d, float beta, float kappa,
                               float *__restrict__ f)
    {
        int k0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
        int j = blockIdx.y, i = blockIdx.z;
        if (k0 >= d.nz) return;
        const size_t n = (size_t)d.nx * d.ny * d.nz;
        const int im = wrap(i - 1, d.nx), ip = wrap(i + 1, d.nx);
        const int jm = wrap(j - 1, d.ny), jp = wrap(j + 1, d.ny);

        float rc[VEC + 2], rxm[VEC + 2], rxp[VEC + 2], rym[VEC + 2], ryp[VEC + 2];
#pragma unroll
        for (int t = 0; t < VEC + 2; ++t)
        {
            int k = (k0 - 1 + t + d.nz) % d.nz; // full modulo: nz may be < VEC
            rc[t]  = __ldg(&phi[lin(i, j, k, d)]);
            rxm[t] = __ldg(&phi[lin(im, j, k, d)]);
            rxp[t] = __ldg(&phi[lin(ip, j, k, d)]);
            rym[t] = __ldg(&phi[lin(i, jm, k, d)]);
            ryp[t] = __ldg(&phi[lin(i, jp, k, d)]);
        }
        float dmm[VEC], dmp[VEC], dpm[VEC], dpp[VEC];
#pragma unroll
        for (int t = 0; t < VEC; ++t)
        {
            int k = (k0 + t) % d.nz;
            dmm[t] = __ldg(&phi[lin(im, jm, k, d)]);
            dmp[t] = __ldg(&phi[lin(im, jp, k, d)]);
            dpm[t] = __ldg(&phi[lin(ip, jm, k, d)]);
            dpp[t] = __ldg(&phi[lin(ip, jp, k, d)]);
        }

        const float W1 = 1.f / 18.f, W2 = 1.f / 36.f;
#pragma unroll
        for (int t = 0; t < VEC; ++t)
        {
            int k = k0 + t;
            if (k >= d.nz) break;
            float p = rc[t + 1];
            float lap = 0.f, gx = 0.f, gy = 0.f, gz = 0.f;
#define ACC(v, w, di, dj, dk)                                                  \
            { float q_ = (w) * ((v) - p); lap += q_;                            \
              if (di) gx += (di) * q_; if (dj) gy += (dj) * q_; if (dk) gz += (dk) * q_; }
            STENCIL(t, rc, rxm, rxp, rym, ryp, dmm, dmp, dpm, dpp)
#undef ACC
            float3 v = force(p, lap, gx, gy, gz, beta, kappa);
            size_t o = lin(i, j, k, d);
            f[o] = v.x; f[n + o] = v.y; f[2 * n + o] = v.z;
        }
    }

    // res_z even: VEC = 2 consecutive z cells per thread, BY rows of y per
    // block, the three force components written as float2.
    __global__ __launch_bounds__(BZ *BY, MINB) void k_ypair(const float *__restrict__ phi,
                                                            D d, float beta, float kappa,
                                                            float *__restrict__ f)
    {
        const int nz = d.nz;
        const int k0 = (int)(blockIdx.x * BZ + threadIdx.x) * VEC;
        const int j = blockIdx.y * BY + threadIdx.y, i = blockIdx.z;
        if (k0 >= nz || j >= d.ny) return;
        const size_t n = (size_t)d.nx * d.ny * d.nz;
        const int im = wrap(i - 1, d.nx), ip = wrap(i + 1, d.nx);
        const int jm = wrap(j - 1, d.ny), jp = wrap(j + 1, d.ny);

        const size_t bc = lin(i, j, 0, d), bxm = lin(im, j, 0, d), bxp = lin(ip, j, 0, d);
        const size_t bym = lin(i, jm, 0, d), byp = lin(i, jp, 0, d);
        const size_t bmm = lin(im, jm, 0, d), bmp = lin(im, jp, 0, d);
        const size_t bpm = lin(ip, jm, 0, d), bpp = lin(ip, jp, 0, d);

        float rc[VEC + 2], rxm[VEC + 2], rxp[VEC + 2], rym[VEC + 2], ryp[VEC + 2];
#pragma unroll
        for (int t = 0; t < VEC + 2; ++t)
        {
            int k = k0 - 1 + t; k = k < 0 ? k + nz : (k >= nz ? k - nz : k);
            rc[t]  = __ldg(phi + bc + k);
            rxm[t] = __ldg(phi + bxm + k);
            rxp[t] = __ldg(phi + bxp + k);
            rym[t] = __ldg(phi + bym + k);
            ryp[t] = __ldg(phi + byp + k);
        }
        float dmm[VEC], dmp[VEC], dpm[VEC], dpp[VEC];
#pragma unroll
        for (int t = 0; t < VEC; ++t)
        {
            int k = k0 + t; k = k >= nz ? k - nz : k;
            dmm[t] = __ldg(phi + bmm + k);
            dmp[t] = __ldg(phi + bmp + k);
            dpm[t] = __ldg(phi + bpm + k);
            dpp[t] = __ldg(phi + bpp + k);
        }

        const float W1 = 1.f / 18.f, W2 = 1.f / 36.f;
        float ox[VEC], oy[VEC], oz[VEC];
#pragma unroll
        for (int t = 0; t < VEC; ++t)
        {
            float p = rc[t + 1];
            float lap = 0.f, gx = 0.f, gy = 0.f, gz = 0.f;
#define ACC(v, w, di, dj, dk)                                                  \
            { float q_ = (w) * ((v) - p); lap += q_;                            \
              if (di) gx += (di) * q_; if (dj) gy += (dj) * q_; if (dk) gz += (dk) * q_; }
            STENCIL(t, rc, rxm, rxp, rym, ryp, dmm, dmp, dpm, dpp)
#undef ACC
            float3 v = force(p, lap, gx, gy, gz, beta, kappa);
            ox[t] = v.x; oy[t] = v.y; oz[t] = v.z;
        }

        const size_t o = bc + k0;
        *(float2 *)(f + o)         = make_float2(ox[0], ox[1]);
        *(float2 *)(f + n + o)     = make_float2(oy[0], oy[1]);
        *(float2 *)(f + 2 * n + o) = make_float2(oz[0], oz[1]);
    }

    class SurfaceTensionPhaseField
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_phi,
                   float beta, float kappa)
        {
            auto b = par_phi.request();
            if (b.ndim != 3)
                throw std::runtime_error("par_phi must have shape (res_x, res_y, res_z)");
            if (b.shape[0] < 1 || b.shape[1] < 1 || b.shape[2] < 1)
                throw std::runtime_error("par_phi must be non-empty");
            res_x_ = static_cast<int>(b.shape[0]);
            res_y_ = static_cast<int>(b.shape[1]);
            res_z_ = static_cast<int>(b.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            beta_ = beta;
            kappa_ = kappa;

            ck(cudaMalloc(&d_par_phi_, sizeof(float) * num_cells_), "cudaMalloc par_phi");
            ck(cudaMalloc(&d_o_f_, sizeof(float) * 3 * num_cells_), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_phi_, b.ptr, sizeof(float) * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_phi");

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
        // array of shape (3, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto b = o_f.request();
            if (b.ndim != 4 || b.shape[0] != 3 || b.shape[1] != res_x_ ||
                b.shape[2] != res_y_ || b.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (3, res_x, res_y, res_z)");
            ck(cudaMemcpy(b.ptr, d_o_f_, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~SurfaceTensionPhaseField()
        {
            release();
            cudaFree(d_par_phi_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float beta_ = 0.0f, kappa_ = 0.0f;

        // Input device buffer, laid out exactly as par_phi: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_phi_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (3, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            d_.nx = res_x_; d_.ny = res_y_; d_.nz = res_z_;
        }

        void compute()
        {
            if (d_.nz % VEC == 0)
            {
                dim3 blk(BZ, BY, 1);
                dim3 grd((d_.nz + BZ * VEC - 1) / (BZ * VEC),
                         (d_.ny + BY - 1) / BY, d_.nx);
                k_ypair<<<grd, blk>>>(d_par_phi_, d_, beta_, kappa_, d_o_f_);
            }
            else
            {
                dim3 blk(TB, 1, 1);
                dim3 grd((d_.nz + TB * VEC - 1) / (TB * VEC), d_.ny, d_.nx);
                k_rowblock<<<grd, blk>>>(d_par_phi_, d_, beta_, kappa_, d_o_f_);
            }
            ck(cudaGetLastError(), "surface tension kernel");
        }

        void release() {}

        D d_ = {0, 0, 0};
    };

} // namespace ref_impl

PYBIND11_MODULE(surface_tension_phase_field_ref, m)
{
    m.doc() = "pybind11 + CUDA: the surface tension force of a phase-field two-phase solver";

    py::class_<ref_impl::SurfaceTensionPhaseField>(m, "SurfaceTensionPhaseField")
        .def(py::init<>())
        .def("input", &ref_impl::SurfaceTensionPhaseField::input,
             py::arg("par_phi"), py::arg("beta"), py::arg("kappa"),
             "Input the phase field par_phi and the free-energy coefficients "
             "beta and kappa, copy the array to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &ref_impl::SurfaceTensionPhaseField::exec,
             "Evaluate the surface tension force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::SurfaceTensionPhaseField::output,
             py::arg("o_f"),
             "Output the surface tension force back into a numpy array of "
             "shape (3, res_x, res_y, res_z).");
}
