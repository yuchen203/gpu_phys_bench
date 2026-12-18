#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace py = pybind11;

// P2G onto a MAC grid. Particles are bucketed into fixed-capacity tiles of TSX x TSY x TSZ cells
// (a counting sort over all tiles is the fallback when a tile overflows); each tile is sorted by
// cell in shared memory, every cell's particles are summed in registers by one thread, merged
// into the tile's shared-memory grid and then into the global accumulators; last, momentum is
// divided by mass in place in the output buffers.
static const int TSX = 2, TSY = 4, TSZ = 32;
static const int LX = TSX + 2, LY = TSY + 2, LZ = TSZ + 2;
static const int NL = LX * LY * LZ;
static const int P2G_BLOCK = 256;

struct TileDims {
    int nx, ny, nz;
};

__device__ __forceinline__ int3 cell_ijk(float px, float py, float pz, float inv_ds, int rx, int ry,
                                         int rz) {
    int3 c;
    c.x = min(max((int)floorf(px * inv_ds), 0), rx - 1);
    c.y = min(max((int)floorf(py * inv_ds), 0), ry - 1);
    c.z = min(max((int)floorf(pz * inv_ds), 0), rz - 1);
    return c;
}

__device__ __forceinline__ int tile_of_ijk(int3 c, TileDims td) {
    return ((c.x / TSX) * td.ny + (c.y / TSY)) * td.nz + (c.z / TSZ);
}

template<bool fixed>
__global__ void k_tile_bucket(const float* __restrict__ px, const float* __restrict__ py,
                              const float* __restrict__ pz, const float* __restrict__ vx,
                              const float* __restrict__ vy, const float* __restrict__ vz, int n,
                              float inv_ds, int rx, int ry, int rz, TileDims td,
                              unsigned int* __restrict__ cursor, float4* __restrict__ spos,
                              float2* __restrict__ svel, int capacity,
                              unsigned int* overflow) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = px[i], y = py[i], z = pz[i];
    const int t = tile_of_ijk(cell_ijk(x, y, z, inv_ds, rx, ry, rz), td);
    const unsigned int slot = atomicAdd(&cursor[t], 1u);
    if (!fixed || slot < capacity) {
        const size_t dst = fixed ? (size_t)t * capacity + slot : slot;
        spos[dst] = make_float4(x * inv_ds, y * inv_ds, z * inv_ds, vx[i]);
        svel[dst] = make_float2(vy[i], vz[i]);
    } else {
        atomicExch(overflow, 1u);
    }
}

static const int NCELL = TSX * TSY * TSZ;
static const size_t kSharedFixed =
    sizeof(float) * 6 * NL + sizeof(unsigned int) * (2 * NCELL + 1);
static const size_t kSharedPerParticle = sizeof(unsigned short) + sizeof(unsigned char);

__device__ __forceinline__ void axis_aligned(float g, int c, float* w, int& S) {
    const float t = g - floorf(g);
    w[0] = 1.0f - t; w[1] = t; w[2] = 0.0f;
    S = c + 1;
}
__device__ __forceinline__ void axis_staggered(float g, int c, float* w, int& S) {
    const float f = g - floorf(g);
    const float d = (f >= 0.5f) ? 1.0f : 0.0f;
    const float t = f + 0.5f - d;
    w[0] = (1.0f - d) * (1.0f - t);
    w[1] = d * (1.0f - t) + (1.0f - d) * t;
    w[2] = d * t;
    S = c;
}

__global__ __launch_bounds__(P2G_BLOCK) void k_p2g_cells(
    const float4* __restrict__ sp, const float2* __restrict__ sv,
    const unsigned int* __restrict__ starts, const unsigned int* __restrict__ counts,
    float* __restrict__ mass_x, float* __restrict__ mom_x, float* __restrict__ mass_y,
    float* __restrict__ mom_y, float* __restrict__ mass_z, float* __restrict__ mom_z, int rx,
    int ry, int rz, TileDims td, int capacity, int run_cap) {
    extern __shared__ char smem[];
    float* const sh = (float*)smem;
    unsigned int* const hist = (unsigned int*)(sh + 6 * NL);
    unsigned int* const base = hist + NCELL;
    unsigned short* const order = (unsigned short*)(base + NCELL + 1);
    unsigned char* const cellid = (unsigned char*)(order + run_cap);

    const int t = blockIdx.x;
    const unsigned int cnt = counts[t];
    if (cnt == 0u) return;
    const size_t st = capacity > 0 ? (size_t)t * capacity : starts[t];

    for (int i = threadIdx.x; i < 6 * NL; i += blockDim.x) sh[i] = 0.0f;
    __syncthreads();

    const int tz = t % td.nz;
    const int ty = (t / td.nz) % td.ny;
    const int tx = t / (td.nz * td.ny);
    const int cx0 = tx * TSX, cy0 = ty * TSY, cz0 = tz * TSZ;

    for (unsigned int off = 0; off < cnt; off += (unsigned int)run_cap) {
        const unsigned int chunk = min((unsigned int)run_cap, cnt - off);

        for (int i = threadIdx.x; i < NCELL; i += blockDim.x) hist[i] = 0u;
        __syncthreads();

        for (unsigned int p = threadIdx.x; p < chunk; p += blockDim.x) {
            const float4 a = sp[st + off + p];
            const int ci = min(max((int)floorf(a.x) - cx0, 0), TSX - 1);
            const int cj = min(max((int)floorf(a.y) - cy0, 0), TSY - 1);
            const int ck = min(max((int)floorf(a.z) - cz0, 0), TSZ - 1);
            const int c = (ci * TSY + cj) * TSZ + ck;
            cellid[p] = (unsigned char)c;
            atomicAdd(&hist[c], 1u);
        }
        __syncthreads();

        typedef cub::BlockScan<unsigned int, P2G_BLOCK> Scan;
        __shared__ typename Scan::TempStorage scan_tmp;
        unsigned int running = 0;
        for (int b = 0; b < NCELL; b += P2G_BLOCK) {
            const unsigned int v = hist[b + threadIdx.x];
            unsigned int excl, total;
            Scan(scan_tmp).ExclusiveSum(v, excl, total);
            __syncthreads();
            base[b + threadIdx.x] = running + excl;
            hist[b + threadIdx.x] = running + excl;
            running += total;
            __syncthreads();
        }
        if (threadIdx.x == 0) base[NCELL] = running;
        __syncthreads();

        for (unsigned int p = threadIdx.x; p < chunk; p += blockDim.x)
            order[atomicAdd(&hist[cellid[p]], 1u)] = (unsigned short)p;
        __syncthreads();

        const int cell = threadIdx.x;
        const unsigned int lo = base[cell], hi = base[cell + 1];
        if (lo < hi) {
            const int ci = cell / (TSY * TSZ), cj = (cell / TSZ) % TSY, ck = cell % TSZ;
#pragma unroll
            for (int f = 0; f < 3; ++f) {
                float m[3][3][3], q[3][3][3];
#pragma unroll
                for (int a = 0; a < 3; ++a)
#pragma unroll
                    for (int b = 0; b < 3; ++b)
#pragma unroll
                        for (int c = 0; c < 3; ++c) { m[a][b][c] = 0.0f; q[a][b][c] = 0.0f; }

                int Sx, Sy, Sz;
                for (unsigned int r = lo; r < hi; ++r) {
                    const unsigned int p = order[r];
                    const float4 g = sp[st + off + p];
                    const float2 h = sv[st + off + p];
                    const float val = (f == 0) ? g.w : (f == 1 ? h.x : h.y);
                    float wx[3], wy[3], wz[3];
                    if (f == 0) axis_aligned(g.x, ci, wx, Sx); else axis_staggered(g.x, ci, wx, Sx);
                    if (f == 1) axis_aligned(g.y, cj, wy, Sy); else axis_staggered(g.y, cj, wy, Sy);
                    if (f == 2) axis_aligned(g.z, ck, wz, Sz); else axis_staggered(g.z, ck, wz, Sz);
#pragma unroll
                    for (int a = 0; a < 3; ++a) {
#pragma unroll
                        for (int b = 0; b < 3; ++b) {
                            const float wab = wx[a] * wy[b];
#pragma unroll
                            for (int c = 0; c < 3; ++c) {
                                const float w = wab * wz[c];
                                m[a][b][c] += w;
                                q[a][b][c] += w * val;
                            }
                        }
                    }
                }
                float* const smass = sh + 2 * f * NL;
                float* const smom = smass + NL;
#pragma unroll
                for (int a = 0; a < 3; ++a)
#pragma unroll
                    for (int b = 0; b < 3; ++b)
#pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            if (m[a][b][c] == 0.0f) continue;
                            const int idx = ((Sx + a) * LY + (Sy + b)) * LZ + (Sz + c);
                            atomicAdd(smass + idx, m[a][b][c]);
                            atomicAdd(smom + idx, q[a][b][c]);
                        }
            }
        }
        __syncthreads();
    }

    const int bx = cx0 - 1, by = cy0 - 1, bz = cz0 - 1;
    float* const smass[3] = {sh, sh + 2 * NL, sh + 4 * NL};
    float* const smom[3] = {sh + NL, sh + 3 * NL, sh + 5 * NL};
    float* const gmass[3] = {mass_x, mass_y, mass_z};
    float* const gmom[3] = {mom_x, mom_y, mom_z};
    const int dimx[3] = {rx + 1, rx, rx};
    const int dimy[3] = {ry, ry + 1, ry};
    const int dimz[3] = {rz, rz, rz + 1};

#pragma unroll
    for (int f = 0; f < 3; ++f) {
        const int dx = dimx[f], dy = dimy[f], dz = dimz[f];
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const float m = smass[f][i];
            const float q = smom[f][i];
            if (m == 0.0f && q == 0.0f) continue;
            const int lz = i % LZ;
            const int ly = (i / LZ) % LY;
            const int lx = i / (LZ * LY);
            const int gi = bx + lx, gj = by + ly, gk = bz + lz;
            if (gi < 0 || gi >= dx || gj < 0 || gj >= dy || gk < 0 || gk >= dz) continue;
            const long long o = ((long long)gi * dy + gj) * dz + gk;
            atomicAdd(gmass[f] + o, m);
            atomicAdd(gmom[f] + o, q);
        }
    }
}

__global__ void k_normalize(const float* __restrict__ mass, float* __restrict__ mom, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float m = (i < n) ? mass[i] : 0.0f;
    if (!__any_sync(0xffffffffu, m != 0.0f)) return;
    if (i < n) mom[i] = (m > 0.0f) ? (mom[i] / m) : 0.0f;
}

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class P2gPicFlip
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y)
        {
            auto bp = par_p.request(), bu = par_u.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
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
            ck(cudaMalloc(&d_o_x_, xbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, ybytes), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, zbytes), "cudaMalloc o_z");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_u");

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

        ~P2gPicFlip()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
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

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, (res_x+1, res_y, res_z), (res_x, res_y+1, res_z) and
        // (res_x, res_y, res_z+1). compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_particles_;
            inv_ds_ = (float)res_y_ / len_y_;
            nx_cnt_ = (size_t)(res_x_ + 1) * res_y_ * res_z_;
            ny_cnt_ = (size_t)res_x_ * (res_y_ + 1) * res_z_;
            nz_cnt_ = (size_t)res_x_ * res_y_ * (res_z_ + 1);
            td_.nx = (res_x_ + TSX - 1) / TSX;
            td_.ny = (res_y_ + TSY - 1) / TSY;
            td_.nz = (res_z_ + TSZ - 1) / TSZ;
            num_tiles_ = td_.nx * td_.ny * td_.nz;

            ck(cudaMalloc(&d_mass_x_, sizeof(float) * nx_cnt_), "cudaMalloc mass_x");
            ck(cudaMalloc(&d_mass_y_, sizeof(float) * ny_cnt_), "cudaMalloc mass_y");
            ck(cudaMalloc(&d_mass_z_, sizeof(float) * nz_cnt_), "cudaMalloc mass_z");
            if (n_ <= 0)
                return;

            size_t average_budget = ((size_t)n_ * 4 + num_tiles_ - 1) / num_tiles_;
            capacity_ = (int)std::min((size_t)n_, (average_budget + 127) / 128 * 128);
            ck(cudaMalloc(&d_spos_, sizeof(float4) * num_tiles_ * capacity_), "cudaMalloc spos");
            ck(cudaMalloc(&d_svel_, sizeof(float2) * num_tiles_ * capacity_), "cudaMalloc svel");
            ck(cudaMalloc(&d_counts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc counts");
            ck(cudaMalloc(&d_starts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc starts");
            ck(cudaMalloc(&d_cursor_, sizeof(unsigned int) * num_tiles_), "cudaMalloc cursor");

            cudaFuncAttributes attr;
            ck(cudaFuncGetAttributes(&attr, k_p2g_cells), "cudaFuncGetAttributes");
            int shared_per_block = 0;
            ck(cudaDeviceGetAttribute(&shared_per_block, cudaDevAttrMaxSharedMemoryPerBlock, 0),
               "cudaDeviceGetAttribute");
            const size_t used = attr.sharedSizeBytes + kSharedFixed;
            if ((size_t)shared_per_block <= used + 64 * kSharedPerParticle)
                throw std::runtime_error("the tile shape leaves no shared memory for the sort");
            chunk_cap_ = (int)std::min<size_t>(
                65535, ((size_t)shared_per_block - used) / kSharedPerParticle);

            // a size query only: with a null buffer cub launches nothing
            ck(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, d_counts_, d_starts_,
                                             num_tiles_), "cub size query");
            ck(cudaMalloc(&d_scan_tmp_, scan_bytes_), "cudaMalloc scan tmp");
        }

        void compute()
        {
            const int block = 256;
            float *const d_mom_x = d_o_x_, *const d_mom_y = d_o_y_, *const d_mom_z = d_o_z_;
            const float *const d_px = d_par_p_, *const d_py = d_par_p_ + n_, *const d_pz = d_par_p_ + 2 * (size_t)n_;
            const float *const d_vx = d_par_u_, *const d_vy = d_par_u_ + n_, *const d_vz = d_par_u_ + 2 * (size_t)n_;

            ck(cudaMemsetAsync(d_mass_x_, 0, sizeof(float) * nx_cnt_), "memset mass_x");
            ck(cudaMemsetAsync(d_mom_x, 0, sizeof(float) * nx_cnt_), "memset mom_x");
            ck(cudaMemsetAsync(d_mass_y_, 0, sizeof(float) * ny_cnt_), "memset mass_y");
            ck(cudaMemsetAsync(d_mom_y, 0, sizeof(float) * ny_cnt_), "memset mom_y");
            ck(cudaMemsetAsync(d_mass_z_, 0, sizeof(float) * nz_cnt_), "memset mass_z");
            ck(cudaMemsetAsync(d_mom_z, 0, sizeof(float) * nz_cnt_), "memset mom_z");

            if (n_ > 0)
            {
                const int grid_p = (n_ + block - 1) / block;
                ck(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * num_tiles_), "memset counts");
                ck(cudaMemsetAsync(d_cursor_, 0, sizeof(unsigned int)), "memset cursor");
                k_tile_bucket<true><<<grid_p, block>>>(d_px, d_py, d_pz, d_vx, d_vy, d_vz, n_,
                    inv_ds_, res_x_, res_y_, res_z_, td_, d_counts_, d_spos_, d_svel_, capacity_,
                    d_cursor_);
                unsigned int overflow = 0;
                ck(cudaMemcpy(&overflow, d_cursor_, sizeof(overflow), cudaMemcpyDeviceToHost),
                   "D2H overflow flag");
                int used_capacity = capacity_;
                if (overflow)
                {
                    ck(cub::DeviceScan::ExclusiveSum(d_scan_tmp_, scan_bytes_, d_counts_,
                                                     d_starts_, num_tiles_), "scan counts");
                    ck(cudaMemcpyAsync(d_cursor_, d_starts_, sizeof(unsigned int) * num_tiles_,
                                       cudaMemcpyDeviceToDevice), "copy starts");
                    k_tile_bucket<false><<<grid_p, block>>>(d_px, d_py, d_pz, d_vx, d_vy, d_vz, n_,
                        inv_ds_, res_x_, res_y_, res_z_, td_, d_cursor_, d_spos_, d_svel_, 0, nullptr);
                    used_capacity = 0;
                }
                const int want = used_capacity > 0 ? used_capacity : (int)(
                    ((size_t)n_ + num_tiles_ - 1) / num_tiles_ * 8);
                const int run_cap = std::max(64, std::min(want, chunk_cap_));
                const size_t shmem = kSharedFixed + (size_t)run_cap * kSharedPerParticle;
                k_p2g_cells<<<num_tiles_, P2G_BLOCK, shmem>>>(d_spos_, d_svel_, d_starts_, d_counts_,
                    d_mass_x_, d_mom_x, d_mass_y_, d_mom_y, d_mass_z_, d_mom_z,
                    res_x_, res_y_, res_z_, td_, used_capacity, run_cap);
            }

            k_normalize<<<(int)((nx_cnt_ + block - 1) / block), block>>>(d_mass_x_, d_mom_x, (int)nx_cnt_);
            k_normalize<<<(int)((ny_cnt_ + block - 1) / block), block>>>(d_mass_y_, d_mom_y, (int)ny_cnt_);
            k_normalize<<<(int)((nz_cnt_ + block - 1) / block), block>>>(d_mass_z_, d_mom_z, (int)nz_cnt_);
        }

        void release()
        {
            cudaFree(d_spos_);
            cudaFree(d_svel_);
            cudaFree(d_starts_);
            cudaFree(d_counts_);
            cudaFree(d_cursor_);
            cudaFree(d_scan_tmp_);
            cudaFree(d_mass_x_);
            cudaFree(d_mass_y_);
            cudaFree(d_mass_z_);
            d_spos_ = nullptr;
            d_svel_ = nullptr;
            d_counts_ = d_starts_ = d_cursor_ = nullptr;
            d_scan_tmp_ = nullptr;
            d_mass_x_ = d_mass_y_ = d_mass_z_ = nullptr;
        }

        int n_ = 0;
        float inv_ds_ = 0.0f;
        size_t nx_cnt_ = 0, ny_cnt_ = 0, nz_cnt_ = 0;
        TileDims td_ = {0, 0, 0};
        int num_tiles_ = 0;
        int capacity_ = 0;
        int chunk_cap_ = 0;

        float4 *d_spos_ = nullptr;
        float2 *d_svel_ = nullptr;
        unsigned int *d_counts_ = nullptr, *d_starts_ = nullptr, *d_cursor_ = nullptr;
        void *d_scan_tmp_ = nullptr;
        size_t scan_bytes_ = 0;
        float *d_mass_x_ = nullptr, *d_mass_y_ = nullptr, *d_mass_z_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(p2g_pic_flip_ref, m)
{
    m.doc() = "pybind11 + CUDA: particle-to-grid transfer onto a MAC grid";

    py::class_<ref_impl::P2gPicFlip>(m, "P2gPicFlip")
        .def(py::init<>())
        .def("input", &ref_impl::P2gPicFlip::input,
             py::arg("par_p"), py::arg("par_u"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"),
             "Input the particle positions par_p and velocities par_u, the "
             "cell resolution and len_y (ds = len_y / res_y), copy the arrays "
             "to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::P2gPicFlip::exec,
             "Run the particle-to-grid transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::P2gPicFlip::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the grid velocity u_x, u_y, u_z fields back into numpy "
             "arrays, zero where no mass was accumulated.");
}
