#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    struct Grid
    {
        float ox, oy, oz, invh;
        int nx, ny, nz, nxy;
    };

    struct __align__(16) Grain
    {
        float4 p, a, b;
    };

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

    __global__ __launch_bounds__(256) void k_bbox(const float *__restrict__ p,
                                                 const float *__restrict__ pr,
                                                 int n, unsigned *__restrict__ bb)
    {
        const float *px = p, *py = p + n, *pz = p + 2 * n;
        float mnx = 3.0e38f, mny = 3.0e38f, mnz = 3.0e38f;
        float mxx = -3.0e38f, mxy = -3.0e38f, mxz = -3.0e38f, mxr = 0.0f;
        int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            float x = px[i], y = py[i], z = pz[i], r = pr[i];
            mnx = fminf(mnx, x); mxx = fmaxf(mxx, x);
            mny = fminf(mny, y); mxy = fmaxf(mxy, y);
            mnz = fminf(mnz, z); mxz = fmaxf(mxz, z);
            mxr = fmaxf(mxr, r);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
        {
            mnx = fminf(mnx, __shfl_down_sync(0xffffffffu, mnx, off));
            mny = fminf(mny, __shfl_down_sync(0xffffffffu, mny, off));
            mnz = fminf(mnz, __shfl_down_sync(0xffffffffu, mnz, off));
            mxx = fmaxf(mxx, __shfl_down_sync(0xffffffffu, mxx, off));
            mxy = fmaxf(mxy, __shfl_down_sync(0xffffffffu, mxy, off));
            mxz = fmaxf(mxz, __shfl_down_sync(0xffffffffu, mxz, off));
            mxr = fmaxf(mxr, __shfl_down_sync(0xffffffffu, mxr, off));
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMin(&bb[0], f2o(mnx));
            atomicMin(&bb[1], f2o(mny));
            atomicMin(&bb[2], f2o(mnz));
            atomicMax(&bb[3], f2o(mxx));
            atomicMax(&bb[4], f2o(mxy));
            atomicMax(&bb[5], f2o(mxz));
            atomicMax(&bb[6], f2o(mxr));
        }
    }

    // Sizes the cell grid from the bounding box and the largest radius the
    // k_bbox pass found: cells of edge h = 2 rmax (so a contact never spans
    // more than one neighbouring cell), one empty layer of cells around the
    // box. The grid buffers were allocated for at most maxCells cells; a box
    // too sparse for that gets proportionally larger cells, which stays
    // correct (the 3x3x3 search still covers 2 rmax) at the cost of more
    // candidates per cell. The grid is also written to a host-visible copy so
    // the host can size the count reset and the scan.
    __global__ void k_setup(const unsigned *__restrict__ bb, Grid *__restrict__ g,
                            Grid *__restrict__ hg, long long maxCells)
    {
        float mnx = o2f(bb[0]), mny = o2f(bb[1]), mnz = o2f(bb[2]);
        float mxx = o2f(bb[3]), mxy = o2f(bb[4]), mxz = o2f(bb[5]);
        float rmax = o2f(bb[6]);
        const float ex = mxx - mnx, ey = mxy - mny, ez = mxz - mnz;
        float h = 2.0f * rmax;
        // cells per axis, in float so a sparse box cannot overflow an int
        float invh = 1.0f / h;
        float fx = floorf(ex * invh) + 3.f, fy = floorf(ey * invh) + 3.f, fz = floorf(ez * invh) + 3.f;
        while (fx * fy * fz > 0.999f * (float)maxCells)
        {
            h *= fmaxf(cbrtf(fx * fy * fz / (float)maxCells), 1.01f);
            invh = 1.0f / h;
            fx = floorf(ex * invh) + 3.f; fy = floorf(ey * invh) + 3.f; fz = floorf(ez * invh) + 3.f;
        }
        // widen the cell by the float rounding a cell index can carry, so two
        // grains closer than 2 rmax never land two cells apart
        const float need = 2.0f * rmax *
            (1.0f + (8.0f * fmaxf(fx, fmaxf(fy, fz)) + 16.0f) * 5.96e-8f);
        if (h < need) { h = need; invh = 1.0f / h; }
        const int nx = (int)floorf(ex * invh) + 3;
        const int ny = (int)floorf(ey * invh) + 3;
        const int nz = (int)floorf(ez * invh) + 3;
        Grid r;
        r.ox = mnx - h;
        r.oy = mny - h;
        r.oz = mnz - h;
        r.invh = invh;
        r.nx = nx;
        r.ny = ny;
        r.nz = nz;
        r.nxy = nx * ny;
        *g = r;
        *hg = r;
    }

    __device__ __forceinline__ int cell_of(const Grid &g, float x, float y, float z)
    {
        int ix = min(max((int)((x - g.ox) * g.invh), 1), g.nx - 2);
        int iy = min(max((int)((y - g.oy) * g.invh), 1), g.ny - 2);
        int iz = min(max((int)((z - g.oz) * g.invh), 1), g.nz - 2);
        return iz * g.nxy + iy * g.nx + ix;
    }

    __global__ __launch_bounds__(256) void k_count(const float *__restrict__ p,
                                                  int n, const Grid *__restrict__ gp,
                                                  int *__restrict__ cnt)
    {
        Grid g = *gp;
        const float *px = p, *py = p + n, *pz = p + 2 * n;
        int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            atomicAdd(&cnt[cell_of(g, px[i], py[i], pz[i])], 1);
        }
    }

    __global__ __launch_bounds__(256) void k_scatter(const float *__restrict__ p,
                                                    const float *__restrict__ v,
                                                    const float *__restrict__ w,
                                                    const float *__restrict__ pr,
                                                    int n, const Grid *__restrict__ gp,
                                                    const int *__restrict__ starts,
                                                    int *__restrict__ cnt,
                                                    Grain *__restrict__ svw)
    {
        Grid g = *gp;
        int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            float x = p[i], y = p[i + n], z = p[i + 2 * n];
            int c = cell_of(g, x, y, z);
            int pos = starts[c] + atomicSub(&cnt[c], 1) - 1;
            float r = pr[i];
            Grain q;
            q.p = make_float4(x, y, z, r);
            q.a = make_float4(v[i], v[i + n], v[i + 2 * n], __int_as_float(i));
            q.b = make_float4(w[i], w[i + n], w[i + 2 * n], 0.0f);
            __stcs(&svw[pos].p, q.p);
            __stcs(&svw[pos].a, q.a);
            __stcs(&svw[pos].b, q.b);
        }
    }

    __global__ __launch_bounds__(512) void k_force(const Grain *__restrict__ svw,
                                                  int n, const Grid *__restrict__ gp,
                                                  const int *__restrict__ starts,
                                                  float4 *__restrict__ out4,
                                                  float k_n, float gamma_n,
                                                  float gamma_t, float mu,
                                                  float mcoef, float gravity, float dt)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        Grid g = *gp;

        float4 pi = svw[t].p;
        float4 vi = svw[t].a;
        float4 wi = svw[t].b;
        const float xi = pi.x, yi = pi.y, zi = pi.z, ri = pi.w;

        int ix = min(max((int)((xi - g.ox) * g.invh), 1), g.nx - 2);
        int iy = min(max((int)((yi - g.oy) * g.invh), 1), g.ny - 2);
        int iz = min(max((int)((zi - g.oz) * g.invh), 1), g.nz - 2);

        float fx = 0.0f, fy = 0.0f, fz = 0.0f;
        float tx = 0.0f, ty = 0.0f, tz = 0.0f;

        int base = (iz - 1) * g.nxy + (iy - 1) * g.nx + (ix - 1);
#pragma unroll
        for (int dz = 0; dz < 3; ++dz)
        {
#pragma unroll
            for (int dy = 0; dy < 3; ++dy)
            {
                int c = base + dz * g.nxy + dy * g.nx;
                int jb = __ldg(&starts[c]);
                int je = __ldg(&starts[c + 3]);
                for (int j = jb; j < je; ++j)
                {
                    float4 pj = svw[j].p;
                    float dx = xi - pj.x;
                    float dy2 = yi - pj.y;
                    float dz2 = zi - pj.z;
                    float d2 = dx * dx + dy2 * dy2 + dz2 * dz2;
                    float rs = ri + pj.w;
                    // cheap reject a few ulps beyond the contact distance;
                    // the contact test itself is delta > 0
                    if (d2 >= rs * rs * 1.000001f || d2 <= 0.0f) continue;
                    float dist = sqrtf(d2);
                    float delta = rs - dist;
                    if (!(delta > 0.0f)) continue;
                    float inv = 1.0f / dist;
                    float nx = dx * inv, ny = dy2 * inv, nz = dz2 * inv;

                    float4 vj = svw[j].a;
                    float4 wj = svw[j].b;
                    float sx = ri * wi.x + pj.w * wj.x;
                    float sy = ri * wi.y + pj.w * wj.y;
                    float sz = ri * wi.z + pj.w * wj.z;
                    float rx = vi.x - vj.x - (sy * nz - sz * ny);
                    float ry = vi.y - vj.y - (sz * nx - sx * nz);
                    float rz = vi.z - vj.z - (sx * ny - sy * nx);

                    float vn = rx * nx + ry * ny + rz * nz;
                    float fn = fmaxf(k_n * delta - gamma_n * vn, 0.0f);

                    float vtx = rx - vn * nx;
                    float vty = ry - vn * ny;
                    float vtz = rz - vn * nz;
                    float vt2 = vtx * vtx + vty * vty + vtz * vtz;

                    float ax = fn * nx, ay = fn * ny, az = fn * nz;
                    if (vt2 > 0.0f)
                    {
                        float vtm = sqrtf(vt2);
                        float s = -fminf(gamma_t * vtm, mu * fn) / vtm;
                        float ftx = vtx * s, fty = vty * s, ftz = vtz * s;
                        ax += ftx; ay += fty; az += ftz;
                        tx += ny * ftz - nz * fty;
                        ty += nz * ftx - nx * ftz;
                        tz += nx * fty - ny * ftx;
                    }
                    fx += ax; fy += ay; fz += az;
                }
            }
        }

        float r3 = ri * ri * ri;
        float invm = 1.0f / (mcoef * r3);
        float invI = 2.5f / (mcoef * r3 * ri * ri);
        float sc = -ri * invI;

        float nvx = vi.x + dt * (fx * invm);
        float nvy = vi.y + dt * (fy * invm - gravity);
        float nvz = vi.z + dt * (fz * invm);

        float nwx = wi.x + dt * (tx * sc);
        float nwy = wi.y + dt * (ty * sc);
        float nwz = wi.z + dt * (tz * sc);

        int o = __float_as_int(vi.w);
        __stcs(&out4[3 * o + 0], make_float4(xi + dt * nvx, yi + dt * nvy, zi + dt * nvz, 0.0f));
        __stcs(&out4[3 * o + 1], make_float4(nvx, nvy, nvz, 0.0f));
        __stcs(&out4[3 * o + 2], make_float4(nwx, nwy, nwz, 0.0f));
    }

    __global__ __launch_bounds__(256) void k_split(const float4 *__restrict__ out4, int n,
                                                  float *__restrict__ op,
                                                  float *__restrict__ ov,
                                                  float *__restrict__ ow)
    {
        int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            float4 a = out4[3 * i + 0];
            float4 b = out4[3 * i + 1];
            float4 c = out4[3 * i + 2];
            op[i] = a.x; op[i + n] = a.y; op[i + 2 * n] = a.z;
            ov[i] = b.x; ov[i + n] = b.y; ov[i + 2 * n] = b.z;
            ow[i] = c.x; ow[i + n] = c.y; ow[i + 2 * n] = c.z;
        }
    }

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class Dem
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_w,
                   py::array_t<float, py::array::c_style> par_r,
                   float k_n, float gamma_n, float gamma_t, float mu,
                   float density, float gravity, float dt)
        {
            auto bp = par_p.request(), bv = par_v.request(), bw = par_w.request(),
                 br = par_r.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            if (bw.ndim != 2 || bw.shape[0] != 3 || bw.shape[1] != bp.shape[1])
                throw std::runtime_error("par_w must have shape (3, num_particles)");
            if (br.ndim != 1 || br.shape[0] != bp.shape[1])
                throw std::runtime_error("par_r must have shape (num_particles,)");
            if (bp.shape[1] <= 0)
                throw std::runtime_error("num_particles must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            k_n_ = k_n;
            gamma_n_ = gamma_n;
            gamma_t_ = gamma_t;
            mu_ = mu;
            density_ = density;
            gravity_ = gravity;
            dt_ = dt;

            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            const size_t bytes1 = sizeof(float) * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes3), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes3), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_w_, bytes3), "cudaMalloc par_w");
            ck(cudaMalloc(&d_par_r_, bytes1), "cudaMalloc par_r");
            ck(cudaMalloc(&d_o_p_, bytes3), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_v_, bytes3), "cudaMalloc o_v");
            ck(cudaMalloc(&d_o_w_, bytes3), "cudaMalloc o_w");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_w_, bw.ptr, bytes3, cudaMemcpyHostToDevice), "H2D par_w");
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

        // (3) output: copy the output device buffers into the provided numpy
        // arrays, each of shape (3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_v,
                    py::array_t<float, py::array::c_style> o_w)
        {
            auto bp = o_p.request(), bv = o_v.request(), bw = o_w.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            if (bw.ndim != 2 || bw.shape[0] != 3 || bw.shape[1] != num_particles_)
                throw std::runtime_error("o_w must have shape (3, num_particles)");
            const size_t bytes3 = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes3, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes3, cudaMemcpyDeviceToHost), "D2H o_v");
            ck(cudaMemcpy(bw.ptr, d_o_w_, bytes3, cudaMemcpyDeviceToHost), "D2H o_w");
        }

        ~Dem()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_par_w_);
            cudaFree(d_par_r_);
            cudaFree(d_o_p_);
            cudaFree(d_o_v_);
            cudaFree(d_o_w_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float k_n_ = 0.0f, gamma_n_ = 0.0f, gamma_t_ = 0.0f, mu_ = 0.0f;
        float density_ = 0.0f, gravity_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p, par_v and par_w:
        // float32, (3, num_particles), row-major. compute() may overwrite
        // them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;
        float *d_par_w_ = nullptr;

        // Input device buffer, laid out exactly as par_r: float32,
        // (num_particles,). compute() may overwrite it.
        float *d_par_r_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_v and o_w:
        // float32, (3, num_particles), row-major. compute() writes the result
        // here.
        float *d_o_p_ = nullptr;
        float *d_o_v_ = nullptr;
        float *d_o_w_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;
            mcoef_ = (4.0f / 3.0f) * 3.14159265358979323846f * density_;

            // The grid depends on the data (its bounding box and largest
            // radius), which is only known in compute(); its buffers are sized
            // for up to kCellsPerGrain cells per grain, enough for any
            // reasonably packed input at cell edge 2 rmax.
            maxCells_ = std::max<long long>((long long)kCellsPerGrain * n_, 1 << 16);
            maxCells_ = std::min<long long>(maxCells_, (1ll << 31) - 8);

            ck(cudaMalloc(&d_svw_, sizeof(Grain) * (size_t)n_), "malloc grains");
            ck(cudaMalloc(&d_out_, 3 * sizeof(float4) * (size_t)n_), "malloc out");
            ck(cudaMalloc(&d_cnt_, sizeof(int) * (size_t)maxCells_), "malloc cell counts");
            ck(cudaMalloc(&d_starts_, sizeof(int) * ((size_t)maxCells_ + 2)), "malloc cell starts");
            ck(cudaMalloc(&d_bb_, sizeof(unsigned) * 8), "malloc bbox");
            ck(cudaMalloc(&d_grid_, sizeof(Grid)), "malloc grid");
            ck(cudaMallocHost(&h_grid_, sizeof(Grid)), "malloc host grid");

            // a size query only: with a null buffer cub launches nothing
            tmp_bytes_ = 0;
            cub::DeviceScan::InclusiveSum(nullptr, tmp_bytes_, d_cnt_, d_starts_ + 1,
                                          (int)maxCells_);
            ck(cudaMalloc(&d_tmp_, tmp_bytes_), "malloc cub temp");
        }

        void compute()
        {
            ck(cudaFuncSetAttribute(k_force,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, 0), "carveout");

            const int n = n_;
            if (n == 0) return;
            int nb = (n + 255) / 256;

            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned)), "clear bbox lo");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 5 * sizeof(unsigned)), "clear bbox hi");
            ck(cudaMemsetAsync(d_starts_, 0, sizeof(int)), "clear start");

            k_bbox<<<std::min(nb, 1024), 256>>>(d_par_p_, d_par_r_, n, d_bb_);
            k_setup<<<1, 1>>>(d_bb_, d_grid_, h_grid_, maxCells_);
            // the host needs the cell count to reset the counts and size the scan
            ck(cudaStreamSynchronize(0), "grid readback");
            const int nCells = h_grid_->nxy * h_grid_->nz;

            ck(cudaMemsetAsync(d_cnt_, 0, sizeof(int) * (size_t)nCells), "clear cell counts");
            k_count<<<nb, 256>>>(d_par_p_, n, d_grid_, d_cnt_);
            cub::DeviceScan::InclusiveSum(d_tmp_, tmp_bytes_, d_cnt_, d_starts_ + 1,
                                          nCells);
            k_scatter<<<nb, 256>>>(d_par_p_, d_par_v_, d_par_w_, d_par_r_, n, d_grid_,
                                   d_starts_, d_cnt_, d_svw_);
            k_force<<<(n + 511) / 512, 512>>>(d_svw_, n, d_grid_, d_starts_,
                                              d_out_, k_n_, gamma_n_, gamma_t_, mu_,
                                              mcoef_, gravity_, dt_);
            k_split<<<nb, 256>>>(d_out_, n, d_o_p_, d_o_v_, d_o_w_);
        }

        void release()
        {
            void *ptrs[] = {d_svw_, d_out_, d_cnt_, d_starts_, d_bb_, d_grid_, d_tmp_};
            for (void *p : ptrs)
                if (p) cudaFree(p);
            if (h_grid_) cudaFreeHost(h_grid_);
        }

        static constexpr int kCellsPerGrain = 4;

        int n_ = 0;
        long long maxCells_ = 0;
        float mcoef_ = 0;

        float4 *d_out_ = nullptr;
        Grain *d_svw_ = nullptr;
        int *d_cnt_ = nullptr, *d_starts_ = nullptr;
        unsigned *d_bb_ = nullptr;
        Grid *d_grid_ = nullptr;
        Grid *h_grid_ = nullptr;
        void *d_tmp_ = nullptr;
        size_t tmp_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(dem_ref, m)
{
    m.doc() = "pybind11 + CUDA: one full timestep of a DEM sand simulator";

    py::class_<ref_impl::Dem>(m, "Dem")
        .def(py::init<>())
        .def("input", &ref_impl::Dem::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("par_w"), py::arg("par_r"),
             py::arg("k_n"), py::arg("gamma_n"), py::arg("gamma_t"), py::arg("mu"),
             py::arg("density"), py::arg("gravity"), py::arg("dt"),
             "Input the grain positions, velocities, angular velocities and "
             "radii and the scalar parameters, copy the arrays to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::Dem::exec,
             "Run one full DEM step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::Dem::output,
             py::arg("o_p"), py::arg("o_v"), py::arg("o_w"),
             "Output the stepped position, velocity and angular velocity back "
             "into three numpy arrays, each of shape (3, num_particles).");
}
