#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace py = pybind11;

// APIC P2G onto a MAC grid. Particles are bucketed into tiles of TSX x TSY x TSZ cells as
// 64-byte records (grid-unit position, velocity, C): a fixed capacity per tile when the memory
// allows, with a device-side fallback to an exact counting sort when any tile overflows. Each
// tile block scatters its particles (8 threads per particle, one per stencil node) into a
// shared-memory copy of the tile plus one node of halo, then merges it into the global
// accumulators; last, momentum / mass is written to the outputs.

namespace ref_impl
{
    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    static constexpr int TSX = 4, TSY = 4, TSZ = 16;  // tile extent in cells
    static constexpr int PB = 256;                    // threads per tile block
    static constexpr int TB = 512;                    // threads per particle block

    __global__ void k_clear(float *a, float *b, int n)
    { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) { a[i] = 0.f; b[i] = 0.f; } }

    static const int LX = TSX + 2, LY = TSY + 2, LZ = TSZ + 2;
    static const int NL = LX * LY * LZ;

    struct TD { int nx, ny, nz; };

    __device__ __forceinline__ int tile_of(float x, float y, float z, float inv_ds,
                                           int rx, int ry, int rz, TD td)
    {
        int cx = min(max((int)floorf(x * inv_ds), 0), rx - 1);
        int cy = min(max((int)floorf(y * inv_ds), 0), ry - 1);
        int cz = min(max((int)floorf(z * inv_ds), 0), rz - 1);
        return ((cx / TSX) * td.ny + (cy / TSY)) * td.nz + (cz / TSZ);
    }

    __global__ void k_hist(const float *__restrict__ pp, int np_, float inv_ds,
                           int rx, int ry, int rz, TD td, unsigned *__restrict__ cnt)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= np_) return;
        const size_t n = np_;
        atomicAdd(&cnt[tile_of(pp[i], pp[n + i], pp[2 * n + i], inv_ds, rx, ry, rz, td)], 1u);
    }

    // Writes each particle's 64-byte record into its tile's slot, staged through shared memory
    // so the records leave as whole float4s. FIXED: slot t * capacity + (arrival order), and a
    // particle past the capacity raises *overflow instead. Otherwise the slot comes from cursor
    // (the exclusive scan of the counts); given an overflow flag, the kernel only runs if it is
    // set. Grid-stride over blocks of TB particles.
    template<bool FIXED = false>
    __global__ void k_bucket_transpose(const float *__restrict__ pp, const float *__restrict__ pu,
                             const float *__restrict__ pc, int np_, float inv_ds,
                             int rx, int ry, int rz, TD td,
                             unsigned *__restrict__ cursor, float4 *__restrict__ rec,
                             unsigned capacity = 0, unsigned *overflow = nullptr)
    {
        if (!FIXED && overflow && *overflow == 0) return;
        __shared__ float4 records[4*TB];
        __shared__ unsigned dest[TB];
        const int t=threadIdx.x;
        const size_t n=np_;
        for (long long base = (long long)blockIdx.x*blockDim.x; base < np_;
             base += (long long)gridDim.x*blockDim.x) {
            const int i = (int)base + t;
            if(i<np_) {
                const float x=pp[i], y=pp[n+i], z=pp[2*n+i];
                const int tile=tile_of(x,y,z,inv_ds,rx,ry,rz,td);
                const unsigned slot=atomicAdd(&cursor[tile],1u);
                if constexpr (FIXED) {
                    dest[t]=slot<capacity ? (unsigned)tile*capacity+slot : ~0u;
                    if(slot>=capacity) atomicExch(overflow,1u);
                } else dest[t]=slot;
                records[4*t+0]=make_float4(x*inv_ds,y*inv_ds,z*inv_ds,pu[i]);
                records[4*t+1]=make_float4(pu[n+i],pu[2*n+i],pc[i],pc[n+i]);
                records[4*t+2]=make_float4(pc[2*n+i],pc[3*n+i],pc[4*n+i],pc[5*n+i]);
                records[4*t+3]=make_float4(pc[6*n+i],pc[7*n+i],pc[8*n+i],0.f);
            }
            __syncthreads();
#pragma unroll
            for(int k=0;k<4;++k) {
                const int j=t+k*TB, owner=j/4;
                if(base+owner<np_ && dest[owner] != ~0u)
                    rec[4*(size_t)dest[owner]+j%4]=records[j];
            }
            __syncthreads();
        }
    }

    template<bool BOUNDS>
    __device__ __forceinline__ void scatter_sh(
        float *mass, float *mom, float lx, float ly, float lz,
        float ds, float uc, float c0, float c1, float c2)
    {
        if constexpr (BOUNDS) {
            lx = fminf(fmaxf(lx, -2.0f), (float)(LX + 1));
            ly = fminf(fmaxf(ly, -2.0f), (float)(LY + 1));
            lz = fminf(fmaxf(lz, -2.0f), (float)(LZ + 1));
        }
        const float bx = floorf(lx), by = floorf(ly), bz = floorf(lz);
        const int a = (threadIdx.x >> 2) & 1, b = (threadIdx.x >> 1) & 1, c = threadIdx.x & 1;
        const int i = (int)bx + a, j = (int)by + b, k = (int)bz + c;
        if (BOUNDS && (i < 0 || i >= LX || j < 0 || j >= LY || k < 0 || k >= LZ)) return;
        const float fx = lx-bx, fy=ly-by, fz=lz-bz;
        const float w = (a ? fx : 1-fx) * (b ? fy : 1-fy) * (c ? fz : 1-fz);
        const float ex = ((float)i-lx)*ds, ey=((float)j-ly)*ds, ez=((float)k-lz)*ds;
        const int node = (i*LY+j)*LZ+k;
        atomicAdd(mass+node, w);
        atomicAdd(mom+node, w*(uc+(c0*ex+c1*ey+c2*ez)));
    }

    template<bool BOUNDS>
    __device__ __forceinline__ void scatter_particles(
        const float4 *__restrict__ rec, unsigned st, unsigned cnt,
        float ox, float oy, float oz, float ds, float *sh)
    {
        for (unsigned p = threadIdx.x / 8; p < cnt; p += blockDim.x / 8)
        {
            const float4 a = rec[4 * (size_t)(st + p) + 0];
            const float4 b = rec[4 * (size_t)(st + p) + 1];
            const float4 c = rec[4 * (size_t)(st + p) + 2];
            const float4 d = rec[4 * (size_t)(st + p) + 3];
            const float gx = a.x - ox, gy = a.y - oy, gz = a.z - oz;
            scatter_sh<BOUNDS>(sh, sh + NL, gx, gy - 0.5f, gz - 0.5f, ds, a.w, b.z, b.w, c.x);
            scatter_sh<BOUNDS>(sh + 2 * NL, sh + 3 * NL, gx - 0.5f, gy, gz - 0.5f, ds, b.x, c.y, c.z, c.w);
            scatter_sh<BOUNDS>(sh + 4 * NL, sh + 5 * NL, gx - 0.5f, gy - 0.5f, gz, ds, b.y, d.x, d.y, d.z);
        }
    }

    __global__ __launch_bounds__(PB) void k_p2g_tiled(
        const float4 *__restrict__ rec, const unsigned *__restrict__ starts,
        const unsigned *__restrict__ counts, float ds,
        float *__restrict__ m0, float *__restrict__ q0, float *__restrict__ m1,
        float *__restrict__ q1, float *__restrict__ m2, float *__restrict__ q2,
        int rx, int ry, int rz, TD td, unsigned capacity = 0, const unsigned *overflow = nullptr)
    {
        __shared__ float sh[6 * NL];
        const int t = blockIdx.x;
        const unsigned cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned st = capacity && *overflow == 0 ? (unsigned)t * capacity : starts[t];
        for (int i = threadIdx.x; i < 6 * NL; i += blockDim.x) sh[i] = 0.0f;
        __syncthreads();

        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        const float ox = (float)(tx * TSX - 1), oy = (float)(ty * TSY - 1), oz = (float)(tz * TSZ - 1);

        if (tx > 0 && tx + 1 < td.nx && ty > 0 && ty + 1 < td.ny && tz > 0 && tz + 1 < td.nz)
            scatter_particles<false>(rec, st, cnt, ox, oy, oz, ds, sh);
        else
            scatter_particles<true>(rec, st, cnt, ox, oy, oz, ds, sh);
        __syncthreads();

        const int bx = tx * TSX - 1, by = ty * TSY - 1, bz = tz * TSZ - 1;
        float *const sm[3] = {sh, sh + 2 * NL, sh + 4 * NL};
        float *const sq[3] = {sh + NL, sh + 3 * NL, sh + 5 * NL};
        float *const gm[3] = {m0, m1, m2};
        float *const gq[3] = {q0, q1, q2};
        const int dxs[3] = {rx + 1, rx, rx}, dys[3] = {ry, ry + 1, ry}, dzs[3] = {rz, rz, rz + 1};
#pragma unroll
        for (int f = 0; f < 3; ++f)
        {
            const int dx = dxs[f], dy = dys[f], dz = dzs[f];
            for (int i = threadIdx.x; i < NL; i += blockDim.x)
            {
                const float m = sm[f][i], q = sq[f][i];
                if (m == 0.0f && q == 0.0f) continue;
                const int lz = i % LZ, ly = (i / LZ) % LY, lx = i / (LZ * LY);
                const int gi = bx + lx, gj = by + ly, gk = bz + lz;
                if (gi < 0 || gi >= dx || gj < 0 || gj >= dy || gk < 0 || gk >= dz) continue;
                const size_t o = ((size_t)gi * dy + gj) * dz + gk;
                atomicAdd(gm[f] + o, m);
                atomicAdd(gq[f] + o, q);
            }
        }
    }

    // In place: the momentum was accumulated into the output buffer. A warp whose nodes all
    // have zero mass holds zero momentum from the clear and is left as it is.
    __global__ void k_norm(const float *__restrict__ mass, float *__restrict__ mom, int n)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        const float m = (i < n) ? mass[i] : 0.0f;
        if (!__any_sync(0xffffffffu, m != 0.0f)) return;
        if (i < n) mom[i] = (m > 0.0f) ? mom[i] / m : 0.0f;
    }

    class P2gApic
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> par_c,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y)
        {
            auto bp = par_p.request(), bu = par_u.request(), bc = par_c.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            if (bc.ndim != 3 || bc.shape[0] != 3 || bc.shape[1] != 3 || bc.shape[2] != bp.shape[1])
                throw std::runtime_error("par_c must have shape (3, 3, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_c_, 3 * pbytes), "cudaMalloc par_c");
            ck(cudaMalloc(&d_o_x_, xbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, ybytes), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, zbytes), "cudaMalloc o_z");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_par_c_, bc.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_c");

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
        // arrays, of the staggered shapes above.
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
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMemcpy(bx.ptr, d_o_x_, xbytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(by.ptr, d_o_y_, ybytes, cudaMemcpyDeviceToHost), "D2H o_y");
            ck(cudaMemcpy(bz.ptr, d_o_z_, zbytes, cudaMemcpyDeviceToHost), "D2H o_z");
        }

        ~P2gApic()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_c_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Input device buffer, laid out exactly as par_c: float32,
        // (3, 3, num_particles), row-major. compute() may overwrite it.
        float *d_par_c_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, (res_x+1, res_y, res_z), (res_x, res_y+1, res_z) and
        // (res_x, res_y, res_z+1). compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            np_ = num_particles_;
            rx_ = res_x_; ry_ = res_y_; rz_ = res_z_;
            ds_ = len_y_ / (float)res_y_;
            size_t n[3] = {(size_t)(rx_ + 1) * ry_ * rz_, (size_t)rx_ * (ry_ + 1) * rz_,
                           (size_t)rx_ * ry_ * (rz_ + 1)};
            td_.nx = (rx_ + TSX - 1) / TSX;
            td_.ny = (ry_ + TSY - 1) / TSY;
            td_.nz = (rz_ + TSZ - 1) / TSZ;
            nt_ = td_.nx * td_.ny * td_.nz;
            ck(cudaMalloc(&d_cnt_t_, ((size_t)nt_ + 1) * 4), "tile counts");
            ck(cudaMalloc(&d_start_t_, ((size_t)nt_ + 1) * 4), "tile starts");
            ck(cudaMalloc(&d_cur_, ((size_t)nt_ + 1) * 4), "tile cursor");
            // fixed capacity: four times the mean tile load, when tiles average 32 or more
            capacity_ = 0;
            if ((size_t)np_ >= (size_t)nt_ * 32)
                capacity_ = (unsigned)((4 * (size_t)np_ + (size_t)nt_ * 128 - 1) / ((size_t)nt_ * 128)) * 128;
            if (capacity_) {
                size_t available = 0, total = 0;
                ck(cudaMemGetInfo(&available, &total), "device memory capacity");
                const size_t reserve = (n[0] + n[1] + n[2]) * sizeof(float) + 64 * 1024 * 1024;
                const size_t record_bytes = 4 * (size_t)capacity_ * nt_ * sizeof(float4);
                if (available <= reserve || record_bytes > available - reserve)
                    capacity_ = 0;
            }
            const size_t records = capacity_ ? (size_t)capacity_ * nt_ : (size_t)np_;
            cudaError_t allocation = cudaMalloc(&d_rec_, 4 * records * sizeof(float4));
            if (allocation == cudaErrorMemoryAllocation && capacity_) {
                const cudaError_t pending = cudaGetLastError();
                if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation)
                    ck(pending, "records allocation");
                capacity_ = 0;
                allocation = cudaMalloc(&d_rec_, 4 * (size_t)np_ * sizeof(float4));
            }
            ck(allocation, "records");
            ck(cudaMalloc(&d_overflow_, sizeof(unsigned)), "bucket overflow");
            {
                int sms = 0;
                ck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0), "SM count");
                fallback_blocks_ = 4 * sms;
            }
            // a size query only: with a null buffer cub launches nothing
            { size_t b = 0;
              cub::DeviceScan::ExclusiveSum(nullptr, b, (unsigned *)nullptr, (unsigned *)nullptr, nt_ + 1);
              cub_ = b; ck(cudaMalloc(&d_tmp_, cub_), "cub temp"); }
            for (int f = 0; f < 3; ++f)
            {
                nf_[f] = n[f];
                ck(cudaMalloc(&d_mass_[f], n[f] * 4), "mass");
            }
        }

        void compute()
        {
            // momentum is accumulated straight into the outputs and divided in place
            float *const d_mom[3] = {d_o_x_, d_o_y_, d_o_z_};
            const float *const d_p = d_par_p_, *const d_u = d_par_u_, *const d_c = d_par_c_;
            for (int f = 0; f < 3; ++f)
                k_clear<<<(int)((nf_[f] + 255) / 256), 256>>>(d_mass_[f], d_mom[f], (int)nf_[f]);
            if (np_ > 0) {
                const int nb = (np_ + TB - 1) / TB;
                ck(cudaMemsetAsync(d_cnt_t_, 0, ((size_t)nt_ + 1) * 4), "clear counts");
                if (capacity_) {
                    ck(cudaMemsetAsync(d_overflow_, 0, sizeof(unsigned)), "clear overflow");
                    k_bucket_transpose<true><<<nb, TB>>>(d_p, d_u, d_c, np_, 1.f / ds_, rx_, ry_, rz_, td_,
                                                       d_cnt_t_, d_rec_, capacity_, d_overflow_);
                } else
                    k_hist<<<nb, TB>>>(d_p, np_, 1.f / ds_, rx_, ry_, rz_, td_, d_cnt_t_);
                // exact counting sort: always without a fixed capacity, otherwise only when a
                // tile overflowed (the kernel then checks the flag and returns at once)
                { size_t b = cub_;
                  ck(cub::DeviceScan::ExclusiveSum(d_tmp_, b, d_cnt_t_, d_start_t_, nt_ + 1),
                     "scan counts"); }
                ck(cudaMemcpyAsync(d_cur_, d_start_t_, (size_t)nt_ * 4,
                                   cudaMemcpyDeviceToDevice), "cursor");
                // as a fallback it usually returns at once, so it gets a small grid
                k_bucket_transpose<false><<<capacity_ ? std::min(nb, fallback_blocks_) : nb, TB>>>(d_p, d_u, d_c, np_, 1.f / ds_, rx_, ry_, rz_, td_,
                                     d_cur_, d_rec_, 0, capacity_ ? d_overflow_ : nullptr);
                k_p2g_tiled<<<nt_, PB>>>(d_rec_, d_start_t_, d_cnt_t_, ds_,
                                         d_mass_[0], d_mom[0], d_mass_[1], d_mom[1],
                                         d_mass_[2], d_mom[2], rx_, ry_, rz_, td_, capacity_, d_overflow_);
            }
            for (int f = 0; f < 3; ++f)
                k_norm<<<(int)((nf_[f] + 255) / 256), 256>>>(d_mass_[f], d_mom[f], (int)nf_[f]);
        }

        void release()
        {
            for (void **q : {(void **)&d_cnt_t_, (void **)&d_start_t_, (void **)&d_cur_,
                             (void **)&d_rec_, (void **)&d_tmp_, (void **)&d_overflow_})
                if (*q) { cudaFree(*q); *q = nullptr; }
            for (int f = 0; f < 3; ++f)
                if (d_mass_[f]) { cudaFree(d_mass_[f]); d_mass_[f] = nullptr; }
        }

        int np_ = 0, rx_ = 0, ry_ = 0, rz_ = 0; float ds_ = 0.f;
        TD td_{}; int nt_ = 0; size_t cub_ = 0;
        unsigned *d_cnt_t_ = nullptr, *d_start_t_ = nullptr, *d_cur_ = nullptr;
        unsigned capacity_ = 0, *d_overflow_ = nullptr;
        int fallback_blocks_ = 1;
        float4 *d_rec_ = nullptr; void *d_tmp_ = nullptr;
        size_t nf_[3] = {0, 0, 0};
        float *d_mass_[3] = {nullptr, nullptr, nullptr};
    };

} // namespace ref_impl

PYBIND11_MODULE(p2g_apic_ref, m)
{
    m.doc() = "pybind11 + CUDA: APIC particle-to-grid transfer onto a MAC grid";

    py::class_<ref_impl::P2gApic>(m, "P2gApic")
        .def(py::init<>())
        .def("input", &ref_impl::P2gApic::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_c"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"),
             "Input the particle positions par_p, velocities par_u and affine "
             "matrices par_c, the cell resolution and len_y (ds = len_y / "
             "res_y), copy the arrays to the device, keep the scalars, and "
             "allocate.")
        .def("exec", &ref_impl::P2gApic::exec,
             "Run the particle-to-grid transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::P2gApic::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the grid velocity u_x, u_y, u_z fields back into numpy "
             "arrays, zero where no mass was accumulated.");
}
