#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Grains are binned into a uniform grid of cells at least 2 rmax wide and
    // renumbered cell by cell; each grain then gathers the force from every
    // grain in the 3x3x3 cells around its own, in sorted order, and writes it
    // at its input index.
    static const int TB = 256;   // setup kernels
    static const int TBF = 512;  // force kernel
    static const int TBFB = 2;   // force kernel: min blocks per SM

    struct G
    {
        float lo[3], inv;
        int dim[3], ncell;
    };

    __device__ __forceinline__ int cidx(int i, int j, int k, G g)
    {
        return (k * g.dim[1] + j) * g.dim[0] + i;
    }

    __device__ __forceinline__ void cellijk(float x, float y, float z, G g, int &i, int &j, int &k)
    {
        i = min(max((int)((x - g.lo[0]) * g.inv), 0), g.dim[0] - 1);
        j = min(max((int)((y - g.lo[1]) * g.inv), 0), g.dim[1] - 1);
        k = min(max((int)((z - g.lo[2]) * g.inv), 0), g.dim[2] - 1);
    }

    // cnt[q + 2] += 1 for the cell q of every grain (cnt[0], cnt[1] stay 0)
    __global__ void __launch_bounds__(TB) k_cellcount(const float *__restrict__ p, int n, G g,
                                                      int *__restrict__ cnt)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        int i, j, k;
        cellijk(__ldg(&p[t]), __ldg(&p[n + t]), __ldg(&p[2 * n + t]), g, i, j, k);
        atomicAdd(&cnt[cidx(i, j, k, g) + 2], 1);
    }

    // After the scan cur[q + 1] is the start of cell q; claiming slots by
    // incrementing it leaves cur[q] = start of cell q and cur[q + 1] = its end.
    __global__ void __launch_bounds__(TB) k_cellfill(const float *__restrict__ p, int n, G g,
                                                     int *__restrict__ cur, int *__restrict__ perm)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        int i, j, k;
        cellijk(__ldg(&p[t]), __ldg(&p[n + t]), __ldg(&p[2 * n + t]), g, i, j, k);
        int d = atomicAdd(&cur[cidx(i, j, k, g) + 1], 1);
        perm[d] = t;
    }

    // position + radius and velocity, in sorted order
    __global__ void __launch_bounds__(TB) k_pack(const float *__restrict__ p, const float *__restrict__ v,
                                                 const float *__restrict__ r, const int *__restrict__ perm,
                                                 int n, float4 *__restrict__ p4, float4 *__restrict__ v4)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        int o = perm[t];
        p4[t] = make_float4(__ldg(&p[o]), __ldg(&p[n + o]), __ldg(&p[2 * n + o]), __ldg(&r[o]));
        v4[t] = make_float4(__ldg(&v[o]), __ldg(&v[n + o]), __ldg(&v[2 * n + o]), 0.f);
    }

    __device__ __forceinline__ void pairforce(float4 pi, float4 vi, float4 pj, float4 vj,
                                              float kn, float gn,
                                              float &fx, float &fy, float &fz)
    {
        float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
        float d2 = dx * dx + dy * dy + dz * dz;
        float rs = pi.w + pj.w;
        // cheap reject a few ulps beyond the contact distance; the contact
        // test itself is delta > 0 on the computed distance
        if (d2 >= rs * rs * 1.000001f) return;
        float dist = sqrtf(d2);
        float delta = rs - dist;
        if (!(delta > 0.f)) return;
        float inv = 1.f / dist;
        float nx = dx * inv, ny = dy * inv, nz = dz * inv;
        float vn = (vi.x - vj.x) * nx + (vi.y - vj.y) * ny + (vi.z - vj.z) * nz;
        float raw = kn * delta - gn * vn;
        float fn = raw > 0.f ? raw : 0.f;
        fx += fn * nx; fy += fn * ny; fz += fn * nz;
    }

    // st[q] .. st[q + 1] is the sorted range of cell q; the three cells of a
    // row are consecutive, so each row of the neighbourhood is one range.
    __global__ void __launch_bounds__(TBF, TBFB) k_force(const float4 *__restrict__ p4,
                                                         const float4 *__restrict__ v4,
                                                         const int *__restrict__ st,
                                                         const int *__restrict__ perm,
                                                         int n, G g, float kn, float gn,
                                                         float4 *__restrict__ f4)
    {
        int t = (gridDim.x - 1 - blockIdx.x) * blockDim.x + threadIdx.x;
        if (t >= n) return;
        float4 pi = p4[t];
        float4 vi = v4[t];
        int ci, cj, ck_;
        cellijk(pi.x, pi.y, pi.z, g, ci, cj, ck_);
        float fx = 0.f, fy = 0.f, fz = 0.f;
        const int i0 = max(ci - 1, 0), i1 = min(ci + 1, g.dim[0] - 1);
        for (int dk = -1; dk <= 1; ++dk)
        {
            int kk = ck_ + dk; if (kk < 0 || kk >= g.dim[2]) continue;
            for (int dj = -1; dj <= 1; ++dj)
            {
                int jj = cj + dj; if (jj < 0 || jj >= g.dim[1]) continue;
                const int lo = __ldg(&st[cidx(i0, jj, kk, g)]);
                const int hi = __ldg(&st[cidx(i1, jj, kk, g) + 1]);
                for (int s = lo; s < hi; ++s)
                {
                    if (s == t) continue;
                    pairforce(pi, vi, p4[s], v4[s], kn, gn, fx, fy, fz);
                }
            }
        }
        f4[perm[t]] = make_float4(fx, fy, fz, 0.f);
    }

    __global__ void __launch_bounds__(TB) k_split(const float4 *__restrict__ f4, int n,
                                                  float *__restrict__ f)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        float4 a = f4[t];
        f[t] = a.x; f[n + t] = a.y; f[2 * n + t] = a.z;
    }

    // Order-preserving float <-> uint map, so atomicMin/atomicMax on the
    // uints are exact float min/max.
    __device__ __forceinline__ unsigned f2o(float f)
    {
        unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }

    __device__ __forceinline__ float o2f(unsigned o)
    {
        unsigned u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
        return __uint_as_float(u);
    }

    // bb[0..2] = min x/y/z, bb[3..5] = max x/y/z, bb[6] = max radius.
    __global__ void __launch_bounds__(256) k_bounds(const float *__restrict__ p,
                                                    const float *__restrict__ r,
                                                    int n, unsigned *__restrict__ bb)
    {
        float mn0 = 1e30f, mn1 = 1e30f, mn2 = 1e30f;
        float mx0 = -1e30f, mx1 = -1e30f, mx2 = -1e30f, mr = 0.f;
        const int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            float x = __ldg(&p[i]), y = __ldg(&p[n + i]), z = __ldg(&p[2 * n + i]);
            mn0 = fminf(mn0, x); mx0 = fmaxf(mx0, x);
            mn1 = fminf(mn1, y); mx1 = fmaxf(mx1, y);
            mn2 = fminf(mn2, z); mx2 = fmaxf(mx2, z);
            mr = fmaxf(mr, __ldg(&r[i]));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            mn0 = fminf(mn0, __shfl_down_sync(0xffffffffu, mn0, off));
            mn1 = fminf(mn1, __shfl_down_sync(0xffffffffu, mn1, off));
            mn2 = fminf(mn2, __shfl_down_sync(0xffffffffu, mn2, off));
            mx0 = fmaxf(mx0, __shfl_down_sync(0xffffffffu, mx0, off));
            mx1 = fmaxf(mx1, __shfl_down_sync(0xffffffffu, mx1, off));
            mx2 = fmaxf(mx2, __shfl_down_sync(0xffffffffu, mx2, off));
            mr = fmaxf(mr, __shfl_down_sync(0xffffffffu, mr, off));
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMin(&bb[0], f2o(mn0));
            atomicMin(&bb[1], f2o(mn1));
            atomicMin(&bb[2], f2o(mn2));
            atomicMax(&bb[3], f2o(mx0));
            atomicMax(&bb[4], f2o(mx1));
            atomicMax(&bb[5], f2o(mx2));
            atomicMax(&bb[6], f2o(mr));
        }
    }

    // The grid from the bounds: cells of edge 2 rmax over the bounding box,
    // widened by the float rounding a cell index can carry so two touching
    // grains never land two cells apart. The count/start arrays were
    // allocated for at most max_cells cells; a box too sparse for that gets
    // proportionally larger cells, which stays correct. Written to pinned host
    // memory: the host needs ncell to size the reset and the scan, and passes
    // the grid to the kernels by value.
    __global__ void k_grid(const unsigned *__restrict__ bb, long long max_cells,
                           G *__restrict__ out)
    {
        G g{};
        const float rmax = o2f(bb[6]);
        float e[3];
        for (int c = 0; c < 3; ++c)
        {
            g.lo[c] = o2f(bb[c]);
            e[c] = o2f(bb[3 + c]) - g.lo[c];
        }
        float cell = 2.f * rmax;
        float inv = 1.f / cell;
        float d[3];
        for (;;)
        {
            // cells per axis, in float so a sparse box cannot overflow an int
            for (int c = 0; c < 3; ++c) d[c] = floorf(e[c] * inv) + 1.f;
            const float tot = d[0] * d[1] * d[2];
            if (tot <= 0.999f * (float)max_cells) break;
            cell *= fmaxf(cbrtf(tot / (float)max_cells), 1.01f);
            inv = 1.f / cell;
        }
        const float need = 2.f * rmax *
            (1.f + (8.f * fmaxf(d[0], fmaxf(d[1], d[2])) + 16.f) * 5.96e-8f);
        if (cell < need) { cell = need; inv = 1.f / cell; }
        long long tot = 1;
        for (int c = 0; c < 3; ++c)
        {
            g.dim[c] = (int)floorf(e[c] * inv) + 1;
            tot *= g.dim[c];
        }
        g.inv = inv;
        g.ncell = (int)tot;
        *out = g;
    }

    class ContactDem
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_r,
                   float k_n, float gamma_n)
        {
            auto bp = par_p.request(), bv = par_v.request(), br = par_r.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            if (br.ndim != 1 || br.shape[0] != bp.shape[1])
                throw std::runtime_error("par_r must have shape (num_particles,)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            k_n_ = k_n;
            gamma_n_ = gamma_n;

            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            const size_t bytes1 = sizeof(float) * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes3), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes3), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_r_, bytes1), "cudaMalloc par_r");
            ck(cudaMalloc(&d_o_f_, bytes3), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_r_, br.ptr, bytes1, cudaMemcpyHostToDevice), "H2D par_r");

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
        // array of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 2 || bf.shape[0] != 3 || bf.shape[1] != num_particles_)
                throw std::runtime_error("o_f must have shape (3, num_particles)");
            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes3, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~ContactDem()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_par_r_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float k_n_ = 0.0f, gamma_n_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;

        // Input device buffer, laid out exactly as par_r: float32,
        // (num_particles,). compute() may overwrite it.
        float *d_par_r_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;
            // The grid depends on the data (its bounding box and largest
            // radius), which is only known in compute(); the per-cell arrays
            // are sized for up to kCellsPerGrain cells per grain, enough for
            // any reasonably packed input at cell edge 2 rmax.
            max_cells_ = std::max<long long>((long long)kCellsPerGrain * n_, 1 << 16);
            max_cells_ = std::min<long long>(max_cells_, (1ll << 31) - 16);
            const size_t n = (size_t)n_;
            ck(cudaMalloc(&d_p4_, n * sizeof(float4)), "malloc p4");
            ck(cudaMalloc(&d_v4_, n * sizeof(float4)), "malloc v4");
            ck(cudaMalloc(&d_perm_, n * sizeof(int)), "malloc perm");
            ck(cudaMalloc(&d_f4_, n * sizeof(float4)), "malloc f4");
            ck(cudaMalloc(&d_cnt_, ((size_t)max_cells_ + 2) * sizeof(int)), "malloc cnt");
            ck(cudaMalloc(&d_bb_, 8 * sizeof(unsigned)), "malloc bounds");
            ck(cudaMallocHost(&h_g_, sizeof(G)), "malloc host grid");
            // a size query only: with a null buffer cub launches nothing
            size_t b = 0;
            cub::DeviceScan::InclusiveSum(nullptr, b, (const int *)nullptr, (int *)nullptr,
                                          (int)max_cells_ + 1);
            cub_ = b;
            ck(cudaMalloc(&d_tmp_, cub_), "malloc cub temp");
        }

        void compute()
        {
            if (n_ == 0) return;
            // the cell grid: bounds on the device, then the grid on the host
            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned)), "clear bounds");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 5 * sizeof(unsigned)), "clear bounds");
            {
                const int nb = std::min((n_ + 255) / 256, 1024);
                k_bounds<<<nb, 256>>>(d_par_p_, d_par_r_, n_, d_bb_);
            }
            k_grid<<<1, 1>>>(d_bb_, max_cells_, h_g_);
            ck(cudaStreamSynchronize(0), "grid");
            const G g = *h_g_;

            const int gr = (n_ + TB - 1) / TB;
            const int grf = (n_ + TBF - 1) / TBF;
            ck(cudaMemsetAsync(d_cnt_, 0, ((size_t)g.ncell + 2) * sizeof(int)), "clear cnt");
            k_cellcount<<<gr, TB>>>(d_par_p_, n_, g, d_cnt_);
            {
                // in place: d_cnt_[q + 1] becomes the start of cell q
                size_t b = cub_;
                cub::DeviceScan::InclusiveSum(d_tmp_, b, d_cnt_ + 1, d_cnt_ + 1,
                                              g.ncell + 1);
            }
            k_cellfill<<<gr, TB>>>(d_par_p_, n_, g, d_cnt_, d_perm_);
            k_pack<<<gr, TB>>>(d_par_p_, d_par_v_, d_par_r_, d_perm_, n_, d_p4_, d_v4_);
            k_force<<<grf, TBF>>>(d_p4_, d_v4_, d_cnt_, d_perm_, n_, g, k_n_, gamma_n_, d_f4_);
            k_split<<<gr, TB>>>(d_f4_, n_, d_o_f_);
        }

        void release()
        {
            for (void **p : {(void **)&d_p4_, (void **)&d_v4_, (void **)&d_perm_, (void **)&d_f4_,
                             (void **)&d_cnt_, (void **)&d_tmp_, (void **)&d_bb_})
                if (*p) { cudaFree(*p); *p = nullptr; }
            if (h_g_) { cudaFreeHost(h_g_); h_g_ = nullptr; }
        }

        static constexpr int kCellsPerGrain = 4;

        int n_ = 0;
        long long max_cells_ = 0;
        size_t cub_ = 0;
        float4 *d_p4_ = nullptr, *d_v4_ = nullptr, *d_f4_ = nullptr;
        int *d_perm_ = nullptr, *d_cnt_ = nullptr;
        unsigned *d_bb_ = nullptr;
        G *h_g_ = nullptr;
        void *d_tmp_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(contact_dem_ref, m)
{
    m.doc() = "pybind11 + CUDA: the normal contact force of a DEM sand simulator";

    py::class_<ref_impl::ContactDem>(m, "ContactDem")
        .def(py::init<>())
        .def("input", &ref_impl::ContactDem::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("par_r"),
             py::arg("k_n"), py::arg("gamma_n"),
             "Input the grain positions, velocities and radii and the spring "
             "constant k_n and the normal damping gamma_n, copy the arrays to "
             "the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::ContactDem::exec,
             "Evaluate the normal contact force on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::ContactDem::output,
             py::arg("o_f"),
             "Output the total normal contact force back into a numpy array of "
             "shape (3, num_particles).");
}
