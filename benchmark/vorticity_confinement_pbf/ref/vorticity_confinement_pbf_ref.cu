#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace py = pybind11;

namespace ref_impl
{

    // Runs the vorticity confinement step of a Position-Based Fluids
    // simulator: each particle's vorticity is estimated from the velocities
    // of its neighbours, the direction in which that vorticity gets stronger
    // is estimated from the neighbours' vorticity magnitudes, and the
    // resulting force updates the velocity. The kernel gradient, the two
    // sweeps and the update are specified in the task description; this block
    // only pins the array formats. Nothing constrains how neighbours are
    // found or how the particles are stored internally.
    //
    // --- input format ------------------------------------------------------
    // par_p and par_v are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //   par_v[c, n]  shape (3, num_particles): velocity of particle n along
    //                axis c (rows 0/1/2 = x/y/z)
    //
    // The particle count is inferred from those shapes. The scalars are the
    // kernel radius h, the confinement strength vort_eps and the timestep dt.
    //
    // --- output format -----------------------------------------------------
    // The particle velocities after the step, shape (3, num_particles), in
    // the same particle order as the input. The positions are unchanged and
    // are not returned. Nothing is written to disk: the caller supplies the
    // destination array and output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Neighbour search: the particles' bounding box is measured first, then
    // covered by a uniform grid of cells of edge about h / 2 (larger when that
    // would need more than max(4 n, 2^20) cells). The particles are
    // counting-sorted by cell into 32-byte records (position with the
    // original index in w, velocity), so each cell's particles are the
    // contiguous range [off[c], off[c + 1]).

    static const int kCellSub = 2;

    struct Par
    {
        int n;
        int ncx, ncy, ncz;    // cells per axis
        float lox, loy, loz;  // grid origin: the bounding box's low corner
        float inv_cs;         // 1 / cell edge
        int reach;            // ceil(h / cs): cells to search on each side
        float h, h2;
        float g0;             // spiky gradient constant -45 / (pi h^6)
        float s;              // dt * vort_eps
    };

    __device__ __forceinline__ int3 cell_of(float x, float y, float z, const Par &p)
    {
        int3 c;
        c.x = min(max(int(__fmul_rn(x - p.lox, p.inv_cs)), 0), p.ncx - 1);
        c.y = min(max(int(__fmul_rn(y - p.loy, p.inv_cs)), 0), p.ncy - 1);
        c.z = min(max(int(__fmul_rn(z - p.loz, p.inv_cs)), 0), p.ncz - 1);
        return c;
    }

    // Order-preserving map between floats and ints, for atomicMin / atomicMax.
    __device__ __forceinline__ int f2ord(float f)
    {
        int i = __float_as_int(f);
        return i >= 0 ? i : (i ^ 0x7fffffff);
    }
    static inline float ord2f(int i)
    {
        int b = i >= 0 ? i : (i ^ 0x7fffffff);
        float f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    }

    __global__ void k_bbox_init(int *__restrict__ bb)
    {
        int i = threadIdx.x;
        if (i < 3)
            bb[i] = 0x7fffffff;
        else if (i < 6)
            bb[i] = static_cast<int>(0x80000000);
    }

    // bb[0..2] / bb[3..5]: per-axis min / max position, as f2ord values.
    __global__ void k_bbox(const float *__restrict__ src, int *__restrict__ bb, int n)
    {
        float mn[3] = {INFINITY, INFINITY, INFINITY};
        float mx[3] = {-INFINITY, -INFINITY, -INFINITY};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
             i += gridDim.x * blockDim.x)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                float v = src[c * n + i];
                mn[c] = fminf(mn[c], v);
                mx[c] = fmaxf(mx[c], v);
            }
        }
#pragma unroll
        for (int c = 0; c < 3; ++c)
            for (int o = 16; o; o >>= 1)
            {
                mn[c] = fminf(mn[c], __shfl_down_sync(0xffffffff, mn[c], o));
                mx[c] = fmaxf(mx[c], __shfl_down_sync(0xffffffff, mx[c], o));
            }
        __shared__ float smn[3][32], smx[3][32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                smn[c][warp] = mn[c];
                smx[c][warp] = mx[c];
            }
        __syncthreads();
        if (warp == 0)
        {
            int nw = (blockDim.x + 31) >> 5;
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                float a = lane < nw ? smn[c][lane] : INFINITY;
                float b = lane < nw ? smx[c][lane] : -INFINITY;
                for (int o = 16; o; o >>= 1)
                {
                    a = fminf(a, __shfl_down_sync(0xffffffff, a, o));
                    b = fmaxf(b, __shfl_down_sync(0xffffffff, b, o));
                }
                if (lane == 0)
                {
                    atomicMin(&bb[c], f2ord(a));
                    atomicMax(&bb[3 + c], f2ord(b));
                }
            }
        }
    }

    // cr = (cell, rank within the cell) per particle; cnt = particles per cell.
    __global__ void k_cellrank(const float *__restrict__ sp, int2 *__restrict__ cr,
                               int *__restrict__ cnt, const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        int3 c = cell_of(sp[i], sp[p.n + i], sp[2 * p.n + i], p);
        int ci = (c.x * p.ncy + c.y) * p.ncz + c.z;
        cr[i] = make_int2(ci, atomicAdd(&cnt[ci], 1));
    }

    // slot = the sorted position off[cell] + rank of each particle.
    __global__ void k_slot(const int2 *__restrict__ cr, const int *__restrict__ off,
                           int *__restrict__ slot, const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        int2 c = cr[i];
        slot[i] = __ldg(&off[c.x]) + c.y;
    }

    // Writes each particle's record to its slot, two lanes per particle so
    // each record is one full 32-byte store.
    __global__ void k_scatter(const float *__restrict__ sp, const float *__restrict__ sv,
                              const int *__restrict__ slotv, float4 *__restrict__ opv,
                              const Par p)
    {
        const int lane = threadIdx.x & 1;
        int i = blockIdx.x * (blockDim.x / 2) + threadIdx.x / 2;
        if (i >= p.n)
            return;
        int slot = __ldg(&slotv[i]);
        float4 record;
        if (lane == 0)
            record = make_float4(sp[i], sp[p.n + i], sp[2 * p.n + i], __int_as_float(i));
        else
            record = make_float4(sv[i], sv[p.n + i], sv[2 * p.n + i], 0.f);
        opv[2 * slot + lane] = record;
    }

    // Calls f(t, p_t, dx, dy, dz, r2) for every sorted particle t other than
    // the particle itself (0 < r2 = |pi - p_t|^2 < h^2), d = pi - p_t; the
    // records are rec[stride * t]. Rows (a, b) of cells whose (x, y) extent
    // lies farther than h are skipped; ex, ey absorb the rounding of the cell
    // coordinates.
    template <int Stride, typename F>
    __device__ __forceinline__ void for_neighbours(const float4 pi, const float4 *__restrict__ rec,
                                                   const int *__restrict__ off, const Par &p, F &&f)
    {
        int3 c = cell_of(pi.x, pi.y, pi.z, p);
        int z0 = max(c.z - p.reach, 0), z1 = min(c.z + p.reach, p.ncz - 1);
        int ax0 = max(c.x - p.reach, 0), ax1 = min(c.x + p.reach, p.ncx - 1);
        int by0 = max(c.y - p.reach, 0), by1 = min(c.y + p.reach, p.ncy - 1);

        const float fx = __fmul_rn(pi.x - p.lox, p.inv_cs);
        const float fy = __fmul_rn(pi.y - p.loy, p.inv_cs);
        const float radius2 = p.h2 * p.inv_cs * p.inv_cs * 1.00001f;
        const float ex = 8.f * FLT_EPSILON * (fabsf(fx) + ax1 + 2.f);
        const float ey = 8.f * FLT_EPSILON * (fabsf(fy) + by1 + 2.f);

        for (int a = ax0; a <= ax1; ++a)
        {
            const float dxbox = fmaxf(fmaxf(a - fx, fx - (a + 1.f)) - ex, 0.f);
            for (int b = by0; b <= by1; ++b)
            {
                const float dybox = fmaxf(fmaxf(b - fy, fy - (b + 1.f)) - ey, 0.f);
                if (dxbox * dxbox + dybox * dybox > radius2)
                    continue;
                int base = (a * p.ncy + b) * p.ncz;
                int beg = __ldg(&off[base + z0]), end = __ldg(&off[base + z1 + 1]);
#pragma unroll 2
                for (int t = beg; t < end; ++t)
                {
                    float4 pj = __ldg(&rec[Stride * t]);
                    float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
                    float r2 = dx * dx + dy * dy + dz * dz;
                    if (r2 < p.h2 && r2 > 0.f)
                        f(t, pj, dx, dy, dz, r2);
                }
            }
        }
    }

    // (h - r)^2 / r, so that grad W(d) = g0 * spiky(r2) * d (r > 0).
    __device__ __forceinline__ float spiky(float r2, const Par &p)
    {
        float ir = rsqrtf(r2);
        float hr = p.h - r2 * ir;
        return hr * hr * ir;
    }

    // Sweep 1: posmag = (position, |omega|), omg = omega, both in sorted order.
    __global__ __launch_bounds__(512, 3) void k_omega(const float4 *__restrict__ pv,
                                                      const int *__restrict__ off,
                                                      float4 *__restrict__ posmag,
                                                      float4 *__restrict__ omg,
                                                      const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = pv[2 * i];
        float4 vi = pv[2 * i + 1];
        float ox = 0.f, oy = 0.f, oz = 0.f;
        for_neighbours<2>(pi, pv, off, p, [&](int t, float4, float dx, float dy, float dz, float r2)
        {
            float4 vj = __ldg(&pv[2 * t + 1]);
            float gc = spiky(r2, p);
            float ux = vi.x - vj.x, uy = vi.y - vj.y, uz = vi.z - vj.z;
            ox += gc * (uy * dz - uz * dy);
            oy += gc * (uz * dx - ux * dz);
            oz += gc * (ux * dy - uy * dx);
        });
        float wx = p.g0 * ox, wy = p.g0 * oy, wz = p.g0 * oz;
        posmag[i] = make_float4(pi.x, pi.y, pi.z, sqrtf(wx * wx + wy * wy + wz * wz));
        omg[i] = make_float4(wx, wy, wz, 0.f);
    }

    // Sweep 2: eta, N and the new velocity, written to the output in input order.
    __global__ __launch_bounds__(512, 3) void k_confine(const float4 *__restrict__ posmag,
                                                        const float4 *__restrict__ omg,
                                                        const float4 *__restrict__ pv,
                                                        const int *__restrict__ off,
                                                        float *__restrict__ out,
                                                        const Par p)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= p.n)
            return;
        float4 pi = posmag[i];
        float ex = 0.f, ey = 0.f, ez = 0.f;
        for_neighbours<1>(pi, posmag, off, p, [&](int, float4 pj, float dx, float dy, float dz, float r2)
        {
            float gc = spiky(r2, p) * pj.w;
            ex += gc * dx;
            ey += gc * dy;
            ez += gc * dz;
        });
        ex *= p.g0;
        ey *= p.g0;
        ez *= p.g0;
        float el = sqrtf(ex * ex + ey * ey + ez * ez);
        float inv = el > 0.f ? 1.f / el : 0.f;
        ex *= inv;
        ey *= inv;
        ez *= inv;

        float4 w = omg[i];
        float4 v = pv[2 * i + 1];
        int o = __float_as_int(pv[2 * i].w);
        out[o] = v.x + p.s * (ey * w.z - ez * w.y);
        out[p.n + o] = v.y + p.s * (ez * w.x - ex * w.z);
        out[2 * p.n + o] = v.z + p.s * (ex * w.y - ey * w.x);
    }

    class VorticityConfinementPbf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_v,
                   float h,
                   float vort_eps,
                   float dt)
        {
            auto bp = par_p.request(), bv = par_v.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bp.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_particles)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            h_ = h;
            vort_eps_ = vort_eps;
            dt_ = dt;

            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_v_, bytes), "cudaMalloc par_v");
            ck(cudaMalloc(&d_o_v_, bytes), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_p_, bp.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_v_, bv.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_v");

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
        void output(py::array_t<float, py::array::c_style> o_v)
        {
            auto bv = o_v.request();
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_particles_)
                throw std::runtime_error("o_v must have shape (3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~VorticityConfinementPbf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_v_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        float h_ = 0.0f;
        float vort_eps_ = 0.0f;
        float dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_v: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_v_ = nullptr;

        // Output device buffer, laid out exactly as o_v: float32,
        // (3, num_particles), row-major. compute() writes the result here.
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            const float PI = 3.14159265358979323846f;
            p_.n = num_particles_;
            p_.h = h_;
            p_.h2 = h_ * h_;
            p_.g0 = -45.0f / (PI * powf(h_, 6.0f));
            p_.s = dt_ * vort_eps_;

            const size_t n = num_particles_;
            max_cells_ = std::max<size_t>(4 * n, size_t(1) << 20);

            ck(cudaMalloc(&d_pv_, sizeof(float4) * 2 * n), "malloc pv");
            ck(cudaMalloc(&d_cr_, sizeof(int2) * n), "malloc cellrank");
            ck(cudaMalloc(&d_slot_, sizeof(int) * n), "malloc slot");
            ck(cudaMalloc(&d_cnt_, sizeof(int) * (max_cells_ + 1)), "malloc cnt");
            ck(cudaMalloc(&d_off_, sizeof(int) * (max_cells_ + 1)), "malloc off");
            ck(cudaMalloc(&d_posmag_, sizeof(float4) * n), "malloc posmag");
            ck(cudaMalloc(&d_omg_, sizeof(float4) * n), "malloc omg");
            ck(cudaMalloc(&d_bb_, sizeof(int) * 6), "malloc bbox");

            // a size query only: with a null buffer cub launches nothing
            tmp_bytes_ = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, tmp_bytes_, d_cnt_, d_off_,
                                          static_cast<int>(max_cells_ + 1));
            ck(cudaMalloc(&d_tmp_, tmp_bytes_), "malloc cub tmp");
        }

        void compute()
        {
            const int TB = 512;
            const int nb = (num_particles_ + TB - 1) / TB;

            // The bounding box, read back to size the grid.
            k_bbox_init<<<1, 32>>>(d_bb_);
            k_bbox<<<1024, 256>>>(d_par_p_, d_bb_, num_particles_);
            int bb[6];
            ck(cudaMemcpy(bb, d_bb_, sizeof(int) * 6, cudaMemcpyDeviceToHost), "D2H bbox");
            float lo[3], ext[3];
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = ord2f(bb[c]);
                ext[c] = ord2f(bb[3 + c]) - lo[c];
            }

            // Cells of edge h / 2, grown until the grid fits max_cells_.
            float cs = h_ / kCellSub;
            size_t cells;
            for (;;)
            {
                float fx = ext[0] / cs + 1.f, fy = ext[1] / cs + 1.f, fz = ext[2] / cs + 1.f;
                if (fx * fy * fz <= 2.f * max_cells_) // also keeps the int casts in range
                {
                    p_.ncx = std::max(1, int(fx));
                    p_.ncy = std::max(1, int(fy));
                    p_.ncz = std::max(1, int(fz));
                    cells = size_t(p_.ncx) * p_.ncy * p_.ncz;
                    if (cells <= max_cells_)
                        break;
                }
                cs *= 1.26f;
            }
            p_.lox = lo[0];
            p_.loy = lo[1];
            p_.loz = lo[2];
            p_.inv_cs = 1.0f / cs;
            p_.reach = int(ceilf(h_ / cs));

            ck(cudaMemsetAsync(d_cnt_, 0, sizeof(int) * (cells + 1)), "memset cnt");
            k_cellrank<<<nb, TB>>>(d_par_p_, d_cr_, d_cnt_, p_);
            cub::DeviceScan::ExclusiveSum(d_tmp_, tmp_bytes_, d_cnt_, d_off_,
                                          static_cast<int>(cells + 1));
            k_slot<<<nb, TB>>>(d_cr_, d_off_, d_slot_, p_);
            k_scatter<<<(num_particles_ + TB / 2 - 1) / (TB / 2), TB>>>(d_par_p_, d_par_v_, d_slot_,
                                                                        d_pv_, p_);
            k_omega<<<nb, TB>>>(d_pv_, d_off_, d_posmag_, d_omg_, p_);
            k_confine<<<nb, TB>>>(d_posmag_, d_omg_, d_pv_, d_off_, d_o_v_, p_);
        }

        void release()
        {
            cudaFree(d_pv_);
            cudaFree(d_cr_);
            cudaFree(d_slot_);
            cudaFree(d_cnt_);
            cudaFree(d_off_);
            cudaFree(d_posmag_);
            cudaFree(d_omg_);
            cudaFree(d_bb_);
            cudaFree(d_tmp_);
        }

        size_t max_cells_ = 0, tmp_bytes_ = 0;
        Par p_{};
        float4 *d_pv_ = nullptr;   // sorted records (position | index, velocity)
        float4 *d_posmag_ = nullptr; // sorted (position, |omega|)
        float4 *d_omg_ = nullptr;    // sorted omega
        int2 *d_cr_ = nullptr;     // (cell, rank in cell) per particle
        int *d_slot_ = nullptr;    // sorted position per particle
        int *d_cnt_ = nullptr, *d_off_ = nullptr, *d_bb_ = nullptr;
        void *d_tmp_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(vorticity_confinement_pbf_ref, m)
{
    m.doc() = "pybind11 + CUDA: Position-Based Fluids vorticity confinement";

    py::class_<ref_impl::VorticityConfinementPbf>(m, "VorticityConfinementPbf")
        .def(py::init<>())
        .def("input", &ref_impl::VorticityConfinementPbf::input,
             py::arg("par_p"), py::arg("par_v"), py::arg("h"),
             py::arg("vort_eps"), py::arg("dt"),
             "Input the particle positions par_p and velocities par_v and the "
             "scalar parameters, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &ref_impl::VorticityConfinementPbf::exec,
             "Run the vorticity confinement step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::VorticityConfinementPbf::output,
             py::arg("o_v"),
             "Output the updated particle velocities back into a numpy array.");
}
