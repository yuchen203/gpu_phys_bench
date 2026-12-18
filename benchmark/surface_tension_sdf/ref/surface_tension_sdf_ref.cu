#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Every cell's force is zero unless |phi| <= eps, so each thread reads its
    // phi, writes zeros, and only cells inside the band evaluate the 19-cell
    // curvature stencil (recomputing the six neighbour normals on the fly,
    // which keeps the pass to one read of phi and one write of the force).

    constexpr int TB = 256; // threads per block
    constexpr int VEC = 4;  // cells per thread on the float4 path

    constexpr float PI_F = 3.14159265358979323846f;

    struct Dims
    {
        int nx, ny, nz;
    };

    __device__ __forceinline__ size_t lin(int i, int j, int k, Dims d)
    {
        return ((size_t)i * d.ny + j) * d.nz + k;
    }

    // phi with replicated boundaries: each index is clamped into the grid.
    __device__ __forceinline__ float phi_at(const float *__restrict__ p,
                                            int i, int j, int k, Dims d)
    {
        i = min(max(i, 0), d.nx - 1);
        j = min(max(j, 0), d.ny - 1);
        k = min(max(k, 0), d.nz - 1);
        return __ldg(&p[lin(i, j, k, d)]);
    }

    // Stage 1 at (i, j, k), which may lie one cell outside the grid.
    __device__ __forceinline__ float3 normal_at(const float *__restrict__ p,
                                                int i, int j, int k, Dims d,
                                                float inv2ds)
    {
        float gx = (phi_at(p, i + 1, j, k, d) - phi_at(p, i - 1, j, k, d)) * inv2ds;
        float gy = (phi_at(p, i, j + 1, k, d) - phi_at(p, i, j - 1, k, d)) * inv2ds;
        float gz = (phi_at(p, i, j, k + 1, d) - phi_at(p, i, j, k - 1, d)) * inv2ds;
        float m2 = gx * gx + gy * gy + gz * gz;
        float m = sqrtf(m2);
        if (m > 1e-12f)
        {
            float r = 1.0f / m;
            return make_float3(gx * r, gy * r, gz * r);
        }
        return make_float3(0.0f, 0.0f, 0.0f);
    }

    // f = -sigma * kappa * delta(phi) * n at an in-band cell; pc = phi there.
    __device__ __forceinline__ float3 force_at(const float *__restrict__ p,
                                               int i, int j, int k, Dims d,
                                               float inv2ds, float eps, float sigma,
                                               float pc)
    {
        float3 n0 = normal_at(p, i, j, k, d, inv2ds);
        float kap = (normal_at(p, i + 1, j, k, d, inv2ds).x
                     - normal_at(p, i - 1, j, k, d, inv2ds).x
                     + normal_at(p, i, j + 1, k, d, inv2ds).y
                     - normal_at(p, i, j - 1, k, d, inv2ds).y
                     + normal_at(p, i, j, k + 1, d, inv2ds).z
                     - normal_at(p, i, j, k - 1, d, inv2ds).z) * inv2ds;
        float dl = (1.0f / (2.0f * eps)) * (1.0f + cosf(PI_F * pc / eps));
        float s = -sigma * kap * dl;
        return make_float3(s * n0.x, s * n0.y, s * n0.z);
    }

    // res_z % VEC == 0: four cells along z per thread, float4 load of phi;
    // the x component is zeroed here, the y and z components by a memset.
    __global__ void __launch_bounds__(TB) k_force(const float *__restrict__ p, Dims d,
                            float inv2ds, float eps, float sigma, float *__restrict__ f)
    {
        int k0 = (blockIdx.x * blockDim.x + threadIdx.x) * VEC;
        int j = blockIdx.y;
        int i = blockIdx.z;
        if (k0 >= d.nz) return;
        const size_t n = (size_t)d.nx * d.ny * d.nz;
        size_t base = lin(i, j, k0, d);

        float4 q = __ldg((const float4 *)(p + base));
        *(float4 *)(f + base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        float mn = fminf(fminf(fabsf(q.x), fabsf(q.y)), fminf(fabsf(q.z), fabsf(q.w)));
        if (mn > eps) return;

        float pv[VEC] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int v = 0; v < VEC; ++v)
        {
            if (fabsf(pv[v]) > eps) continue;
            float3 fc = force_at(p, i, j, k0 + v, d, inv2ds, eps, sigma, pv[v]);
            f[base + v] = fc.x;
            f[n + base + v] = fc.y;
            f[2 * n + base + v] = fc.z;
        }
    }

    // Any res_z: one cell per thread, writes all three components.
    __global__ void __launch_bounds__(TB) k_force_gen(const float *__restrict__ p, Dims d,
                            float inv2ds, float eps, float sigma, float *__restrict__ f)
    {
        int k = blockIdx.x * blockDim.x + threadIdx.x;
        int j = blockIdx.y;
        int i = blockIdx.z;
        if (k >= d.nz) return;
        const size_t n = (size_t)d.nx * d.ny * d.nz;
        size_t o = lin(i, j, k, d);
        float pc = __ldg(&p[o]);
        float3 fc = make_float3(0.0f, 0.0f, 0.0f);
        if (fabsf(pc) <= eps)
            fc = force_at(p, i, j, k, d, inv2ds, eps, sigma, pc);
        f[o] = fc.x;
        f[n + o] = fc.y;
        f[2 * n + o] = fc.z;
    }

    class SurfaceTensionSdf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the level set
        // into a device buffer of the same layout, allocate a device buffer
        // for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> phi,
                   float len_y, float band, float sigma)
        {
            auto bp = phi.request();
            if (bp.ndim != 3 || bp.shape[0] < 1 || bp.shape[1] < 1 || bp.shape[2] < 1)
                throw std::runtime_error("phi must have shape (res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bp.shape[0]);
            res_y_ = static_cast<int>(bp.shape[1]);
            res_z_ = static_cast<int>(bp.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            len_y_ = len_y;
            band_ = band;
            sigma_ = sigma;

            const size_t bytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_phi_, bytes), "cudaMalloc phi");
            ck(cudaMalloc(&d_o_f_, 3 * bytes), "cudaMalloc o_f");
            ck(cudaMemcpy(d_phi_, bp.ptr, bytes, cudaMemcpyHostToDevice), "H2D phi");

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
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 3 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (3, res_x, res_y, res_z)");
            ck(cudaMemcpy(bf.ptr, d_o_f_, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyDeviceToHost),
               "D2H o_f");
        }

        ~SurfaceTensionSdf()
        {
            release();
            cudaFree(d_phi_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x * res_y * res_z
        float len_y_ = 0.0f, band_ = 0.0f, sigma_ = 0.0f;

        // Input device buffer, laid out exactly as phi: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_phi_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (3, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            d_.nx = res_x_;
            d_.ny = res_y_;
            d_.nz = res_z_;
            float ds = len_y_ / (float)d_.ny;
            inv2ds_ = 1.0f / (2.0f * ds);
            eps_ = band_ * ds;
        }

        void compute()
        {
            const size_t n = num_cells_;
            if (d_.nz % VEC == 0)
            {
                ck(cudaMemsetAsync(d_o_f_ + n, 0, 2 * n * sizeof(float), 0), "memset f");
                dim3 blk(TB, 1, 1);
                dim3 grd((d_.nz + TB * VEC - 1) / (TB * VEC), d_.ny, d_.nx);
                k_force<<<grd, blk>>>(d_phi_, d_, inv2ds_, eps_, sigma_, d_o_f_);
            }
            else
            {
                dim3 blk(TB, 1, 1);
                dim3 grd((d_.nz + TB - 1) / TB, d_.ny, d_.nx);
                k_force_gen<<<grd, blk>>>(d_phi_, d_, inv2ds_, eps_, sigma_, d_o_f_);
            }
        }

        void release() {}

        Dims d_ = {0, 0, 0};
        float inv2ds_ = 0.0f, eps_ = 0.0f;
    };

} // namespace ref_impl

PYBIND11_MODULE(surface_tension_sdf_ref, m)
{
    m.doc() = "pybind11 + CUDA: continuum surface force surface tension on a level set";

    py::class_<ref_impl::SurfaceTensionSdf>(m, "SurfaceTensionSdf")
        .def(py::init<>())
        .def("input", &ref_impl::SurfaceTensionSdf::input,
             py::arg("phi"), py::arg("len_y"), py::arg("band"), py::arg("sigma"),
             "Input the signed distance field phi and the scalar parameters, "
             "copy the array to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::SurfaceTensionSdf::exec,
             "Evaluate the surface tension force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::SurfaceTensionSdf::output,
             py::arg("o_f"),
             "Output the surface tension force back into a numpy array of "
             "shape (3, res_x, res_y, res_z), zero outside the band.");
}
