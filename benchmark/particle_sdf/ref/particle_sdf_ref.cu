#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

// Everything below works in grid units (positions / ds); the field is scaled
// back by ds on output. Samples farther than kReach = r + 3 from every
// particle hold the clamp value 3 (times ds).
static constexpr float kRadius = 0.5f;
static constexpr float kBand = 3.0f;
static constexpr float kReach = kRadius + kBand;

// Cells are grouped into coarse blocks of 4^3. Particles are sorted by cell in
// block-major order (all cells of a block contiguous) in two levels: bucketed
// by block first, then counting-sorted by cell within each block. Keeping the
// first scatter's write frontier to one cursor per block keeps it in L2.
static const int kBlockShift = 2;
static const int kMaxOffsets = 288;
static const int kSortBlock = 64;
static const int kBucketBlock = 256;
static const int kSdfBlock = 64;

// The cell offsets a sample may need to visit: every (dx, dy, dz) whose cell
// lies within kReach of a cell centre, with .w the squared distance from the
// centre to the nearest point of that cell, sorted by .w so the search can stop
// early. It depends only on compile-time constants, so it is built by the
// compiler and lives in constant memory.
struct OffsetTable {
    float4 off[kMaxOffsets];
    int count;
};

constexpr float cabs_half(int d) {
    const float a = (float)(d < 0 ? -d : d) - 0.5f;
    return a > 0.0f ? a : 0.0f;
}

constexpr int ceil_int(float x) {
    const int i = (int)x;
    return ((float)i < x) ? i + 1 : i;
}

constexpr OffsetTable make_offset_table() {
    OffsetTable t{};
    t.count = 0;
    const int span = ceil_int(kReach + 0.5f);
    for (int dx = -span; dx <= span; ++dx)
        for (int dy = -span; dy <= span; ++dy)
            for (int dz = -span; dz <= span; ++dz) {
                const float ax = cabs_half(dx), ay = cabs_half(dy), az = cabs_half(dz);
                const float m2 = ax * ax + ay * ay + az * az;
                if (m2 <= kReach * kReach) {
                    if (t.count < kMaxOffsets) {
                        t.off[t.count].x = (float)dx;
                        t.off[t.count].y = (float)dy;
                        t.off[t.count].z = (float)dz;
                        t.off[t.count].w = m2;
                    }
                    ++t.count;
                }
            }
    // insertion sort by .w (stable; ties do not affect the result)
    for (int a = 1; a < t.count && a < kMaxOffsets; ++a)
        for (int b = a; b > 0 && t.off[b - 1].w > t.off[b].w; --b) {
            const float4 tmp = t.off[b - 1];
            t.off[b - 1] = t.off[b];
            t.off[b] = tmp;
        }
    return t;
}

static_assert(make_offset_table().count <= kMaxOffsets,
              "offset table larger than the constant buffer");

__constant__ OffsetTable c_tab = make_offset_table();

// Every offset stays within the 3x3x3 neighbourhood of coarse blocks.
static_assert((1 << kBlockShift) >= 4, "coarse block narrower than the reach");

static const int kMask = (1 << kBlockShift) - 1;
static const int kCellsPerBlock = 1 << (3 * kBlockShift);
static_assert(kSdfBlock == kCellsPerBlock, "k_sdf runs one thread per cell of a block");
static_assert(kCellsPerBlock >= kSortBlock, "local sort scan would overrun");

__device__ __forceinline__ int block_of(int i, int j, int k, int nby, int nbz) {
    return ((i >> kBlockShift) * nby + (j >> kBlockShift)) * nbz + (k >> kBlockShift);
}

__device__ __forceinline__ long long cell_index(int i, int j, int k, int nby, int nbz) {
    const int local = ((i & kMask) << (2 * kBlockShift)) | ((j & kMask) << kBlockShift) | (k & kMask);
    return (long long)block_of(i, j, k, nby, nbz) * kCellsPerBlock + local;
}

// A particle's cell; a particle on the domain's upper face goes to the last cell.
__device__ __forceinline__ int3 clamp_cell(float gx, float gy, float gz, int rx, int ry, int rz) {
    int3 c;
    c.x = min(max((int)floorf(gx), 0), rx - 1);
    c.y = min(max((int)floorf(gy), 0), ry - 1);
    c.z = min(max((int)floorf(gz), 0), rz - 1);
    return c;
}

// Level 1: particles per coarse block, and each particle's rank in its block.
__global__ void k_block_histogram(const float* __restrict__ par_p, int n, float inv_ds, int rx,
                                  int ry, int rz, int nby, int nbz,
                                  unsigned int* __restrict__ bcount,
                                  unsigned int* __restrict__ rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int3 c = clamp_cell(par_p[i] * inv_ds, par_p[i + n] * inv_ds, par_p[i + 2 * n] * inv_ds,
                              rx, ry, rz);
    rank[i] = atomicAdd(&bcount[block_of(c.x, c.y, c.z, nby, nbz)], 1u);
}

// Level 1: scatter particles, in grid units, into their block's range at
// their rank (after the exclusive scan of the block counts into bstart).
__global__ void k_block_bucket(const float* __restrict__ par_p, int n, float inv_ds, int rx,
                               int ry, int rz, int nby, int nbz,
                               const unsigned int* __restrict__ bstart,
                               const unsigned int* __restrict__ rank,
                               float4* __restrict__ staged) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gx = par_p[i] * inv_ds, gy = par_p[i + n] * inv_ds, gz = par_p[i + 2 * n] * inv_ds;
    const int3 c = clamp_cell(gx, gy, gz, rx, ry, rz);
    const int b = block_of(c.x, c.y, c.z, nby, nbz);
    staged[bstart[b] + rank[i]] = make_float4(gx, gy, gz, 0.0f);
}

// Level 2: one thread block per coarse block counting-sorts its particles by
// cell, writes the cell starts, and flags whether the block is occupied. An
// empty block writes only its first start, which is all k_sdf reads of it
// (as the end of the preceding cell).
__global__ __launch_bounds__(kSortBlock) void k_local_sort(
    const float4* __restrict__ staged, const unsigned int* __restrict__ bstart,
    const unsigned int* __restrict__ bcount, int rx, int ry, int rz, int nby, int nbz,
    float4* __restrict__ sorted, unsigned int* __restrict__ starts,
    unsigned char* __restrict__ block_used) {
    __shared__ unsigned int hist[kCellsPerBlock];
    __shared__ unsigned int base[1];

    const int b = blockIdx.x;
    const unsigned int cnt = bcount[b];
    const unsigned int st = bstart[b];
    if (threadIdx.x == 0) block_used[b] = (cnt != 0);
    if (cnt == 0) {
        if (threadIdx.x == 0) starts[(long long)b * kCellsPerBlock] = st;
        return;
    }
    if (threadIdx.x == 0) base[0] = st;

    for (int t = threadIdx.x; t < kCellsPerBlock; t += blockDim.x) hist[t] = 0u;
    __syncthreads();

    for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
        const float4 q = staged[st + p];
        const int3 c = clamp_cell(q.x, q.y, q.z, rx, ry, rz);
        atomicAdd(&hist[((c.x & kMask) << (2 * kBlockShift)) | ((c.y & kMask) << kBlockShift)
                        | (c.z & kMask)], 1u);
    }
    __syncthreads();

    typedef cub::BlockScan<unsigned int, kSortBlock> Scan;
    __shared__ typename Scan::TempStorage tmp;
    unsigned int running = 0;
    for (int t = 0; t < kCellsPerBlock; t += kSortBlock) {
        const unsigned int v = hist[t + threadIdx.x];
        unsigned int excl, total;
        Scan(tmp).ExclusiveSum(v, excl, total);
        __syncthreads();
        starts[(long long)b * kCellsPerBlock + t + threadIdx.x] = base[0] + running + excl;
        hist[t + threadIdx.x] = running + excl;
        running += total;
        __syncthreads();
    }

    for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
        const float4 q = staged[st + p];
        const int3 c = clamp_cell(q.x, q.y, q.z, rx, ry, rz);
        const int local = ((c.x & kMask) << (2 * kBlockShift)) | ((c.y & kMask) << kBlockShift)
                          | (c.z & kMask);
        sorted[st + atomicAdd(&hist[local], 1u)] = q;
    }
}

// One thread block per candidate coarse block, one thread per cell: visit the
// offset table nearest-first and stop once no remaining cell can be closer than
// the best distance so far.
// The search is latency-bound, so registers are capped for full occupancy.
__global__ __launch_bounds__(kSdfBlock, 1536 / kSdfBlock) void k_sdf(
    const float4* __restrict__ sorted, const unsigned int* __restrict__ starts,
    const int* __restrict__ cand, const unsigned char* __restrict__ block_used, int rx, int ry,
    int rz, int nbx, int nby, int nbz, float ds, float* __restrict__ out) {
    const int cb = cand[blockIdx.x];
    const int bk = cb % nbz, bj = (cb / nbz) % nby, bi = cb / (nbz * nby);

    __shared__ unsigned char nb[27];
    if (threadIdx.x < 27) {
        const int a = threadIdx.x / 9 - 1, b = (threadIdx.x / 3) % 3 - 1, c = threadIdx.x % 3 - 1;
        const int u = bi + a, v = bj + b, w = bk + c;
        nb[threadIdx.x] = (u >= 0 && u < nbx && v >= 0 && v < nby && w >= 0 && w < nbz)
                              ? block_used[(u * nby + v) * nbz + w]
                              : (unsigned char)0;
    }
    __syncthreads();
    const int t = threadIdx.x;
    const int i = (bi << kBlockShift) + (t >> (2 * kBlockShift));
    const int j = (bj << kBlockShift) + ((t >> kBlockShift) & kMask);
    const int k = (bk << kBlockShift) + (t & kMask);
    if (i >= rx || j >= ry || k >= rz) return;
    const long long idx = ((long long)i * ry + j) * rz + k;

    const float cx = (float)i + 0.5f, cy = (float)j + 0.5f, cz = (float)k + 0.5f;
    float best = kReach * kReach;

    const int noff = c_tab.count;
    for (int o_i = 0; o_i < noff; ++o_i) {
        const float4 o = c_tab.off[o_i];
        if (o.w >= best) break;

        const int ni = i + (int)o.x, nj = j + (int)o.y, nk = k + (int)o.z;
        if (ni < 0 || ni >= rx || nj < 0 || nj >= ry || nk < 0 || nk >= rz) continue;
        const int rel = (((ni >> kBlockShift) - bi + 1) * 3 + ((nj >> kBlockShift) - bj + 1)) * 3
                        + ((nk >> kBlockShift) - bk + 1);
        if (!nb[rel]) continue;
        const long long nc = cell_index(ni, nj, nk, nby, nbz);
        const unsigned int st = starts[nc], en = starts[nc + 1];
#pragma unroll 2
        for (unsigned int p = st; p < en; ++p) {
            const float4 q = sorted[p];
            const float dx = cx - q.x, dy = cy - q.y, dz = cz - q.z;
            const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
            best = fminf(best, d2);
        }
    }

    const float phi = sqrtf(best) - kRadius;
    out[idx] = fmaxf(phi, -kBand) * ds;
}

__global__ void k_tail(unsigned int* __restrict__ starts, long long slots, unsigned int n) {
    starts[slots] = n;
}

__global__ void k_fill(float* __restrict__ out, long long n, float v) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = v;
}

// Candidate blocks: those with an occupied block in their 3x3x3 neighbourhood.
// Every other block lies farther than kReach from all particles.
__global__ void k_candidates(const unsigned char* __restrict__ block_used, int nbx, int nby,
                             int nbz, int* __restrict__ cand, unsigned int* __restrict__ count) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nbx * nby * nbz) return;
    const int bk = b % nbz, bj = (b / nbz) % nby, bi = b / (nbz * nby);
    for (int a = max(bi - 1, 0); a <= min(bi + 1, nbx - 1); ++a)
        for (int c = max(bj - 1, 0); c <= min(bj + 1, nby - 1); ++c)
            for (int d = max(bk - 1, 0); d <= min(bk + 1, nbz - 1); ++d)
                if (block_used[(a * nby + c) * nbz + d]) {
                    cand[atomicAdd(count, 1u)] = b;
                    return;
                }
}

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class ParticleSdf
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the array into
        // a device buffer of the same layout, allocate a device buffer for the
        // output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y)
        {
            auto bp = par_p.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            len_y_ = len_y;

            const size_t p_bytes = sizeof(float) * 3 * num_particles_;
            const size_t sdf_bytes = sizeof(float) * res_x_ * res_y_ * res_z_;
            ck(cudaMalloc(&d_par_p_, p_bytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_o_sdf_, sdf_bytes), "cudaMalloc o_sdf");
            ck(cudaMemcpy(d_par_p_, bp.ptr, p_bytes, cudaMemcpyHostToDevice), "H2D par_p");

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
        // array of shape (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_sdf)
        {
            auto bs = o_sdf.request();
            if (bs.ndim != 3 || bs.shape[0] != res_x_ || bs.shape[1] != res_y_ ||
                bs.shape[2] != res_z_)
                throw std::runtime_error("o_sdf must have shape (res_x, res_y, res_z)");
            const size_t sdf_bytes = sizeof(float) * res_x_ * res_y_ * res_z_;
            ck(cudaMemcpy(bs.ptr, d_o_sdf_, sdf_bytes, cudaMemcpyDeviceToHost), "D2H o_sdf");
        }

        ~ParticleSdf()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_o_sdf_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Output device buffer, laid out exactly as o_sdf: float32,
        // (res_x, res_y, res_z), row-major. compute() writes the result here.
        float *d_o_sdf_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            ds_ = len_y_ / (float)res_y_;
            inv_ds_ = (float)res_y_ / len_y_;
            cells_ = (size_t)res_x_ * res_y_ * res_z_;

            nbx_ = (res_x_ + kMask) >> kBlockShift;
            nby_ = (res_y_ + kMask) >> kBlockShift;
            nbz_ = (res_z_ + kMask) >> kBlockShift;
            blocks_ = (size_t)nbx_ * nby_ * nbz_;
            slots_ = blocks_ * kCellsPerBlock;

            const size_t np = num_particles_ > 0 ? (size_t)num_particles_ : 1;
            ck(cudaMalloc(&d_counts_, sizeof(unsigned int) * blocks_), "cudaMalloc counts");
            ck(cudaMalloc(&d_bstart_, sizeof(unsigned int) * blocks_), "cudaMalloc bstart");
            ck(cudaMalloc(&d_rank_, sizeof(unsigned int) * np), "cudaMalloc rank");
            ck(cudaMalloc(&d_starts_, sizeof(unsigned int) * (slots_ + 1)), "cudaMalloc starts");
            ck(cudaMalloc(&d_staged_, sizeof(float4) * np), "cudaMalloc staged");
            ck(cudaMalloc(&d_sorted_, sizeof(float4) * np), "cudaMalloc sorted");
            ck(cudaMalloc(&d_block_, sizeof(unsigned char) * blocks_), "cudaMalloc block");
            ck(cudaMalloc(&d_cand_, sizeof(int) * blocks_), "cudaMalloc cand");
            ck(cudaMalloc(&d_cand_n_, sizeof(unsigned int)), "cudaMalloc cand_n");
            ck(cudaMallocHost(&h_cand_n_, sizeof(unsigned int)), "cudaMallocHost cand_n");
            // a size query only: with a null buffer cub launches nothing
            ck(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, d_counts_, d_bstart_,
                                             (int)blocks_), "scan size");
            ck(cudaMalloc(&d_scan_tmp_, scan_bytes_), "cudaMalloc scan tmp");
        }

        void compute()
        {
            const int n = num_particles_;
            ck(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * blocks_), "memset");
            ck(cudaMemsetAsync(d_block_, 0, sizeof(unsigned char) * blocks_), "memset");
            ck(cudaMemsetAsync(d_cand_n_, 0, sizeof(unsigned int)), "memset");

            if (n > 0) {
                const int grid = (n + kBucketBlock - 1) / kBucketBlock;
                k_block_histogram<<<grid, kBucketBlock>>>(d_par_p_, n, inv_ds_, res_x_, res_y_,
                                                          res_z_, nby_, nbz_, d_counts_, d_rank_);
                ck(cub::DeviceScan::ExclusiveSum(d_scan_tmp_, scan_bytes_, d_counts_, d_bstart_,
                                                 (int)blocks_), "scan");
                k_block_bucket<<<grid, kBucketBlock>>>(d_par_p_, n, inv_ds_, res_x_, res_y_, res_z_,
                                                       nby_, nbz_, d_bstart_, d_rank_, d_staged_);
                k_local_sort<<<(int)blocks_, kSortBlock>>>(d_staged_, d_bstart_, d_counts_, res_x_,
                                                           res_y_, res_z_, nby_, nbz_, d_sorted_,
                                                           d_starts_, d_block_);
            }
            k_tail<<<1, 1>>>(d_starts_, (long long)slots_, (unsigned int)n);

            k_fill<<<(int)((cells_ + 255) / 256), 256>>>(d_o_sdf_, (long long)cells_, kBand * ds_);

            k_candidates<<<(int)((blocks_ + 255) / 256), 256>>>(d_block_, nbx_, nby_, nbz_, d_cand_,
                                                               d_cand_n_);
            ck(cudaMemcpyAsync(h_cand_n_, d_cand_n_, sizeof(unsigned int), cudaMemcpyDeviceToHost),
               "D2H cand_n");
            ck(cudaStreamSynchronize(0), "sync");
            if (*h_cand_n_ > 0)
                k_sdf<<<(int)*h_cand_n_, kSdfBlock>>>(d_sorted_, d_starts_, d_cand_, d_block_,
                                                      res_x_, res_y_, res_z_, nbx_, nby_, nbz_, ds_,
                                                      d_o_sdf_);
        }

        void release()
        {
            cudaFree(d_counts_);
            cudaFree(d_bstart_);
            cudaFree(d_rank_);
            cudaFree(d_starts_);
            cudaFree(d_staged_);
            cudaFree(d_sorted_);
            cudaFree(d_block_);
            cudaFree(d_cand_);
            cudaFree(d_cand_n_);
            cudaFree(d_scan_tmp_);
            if (h_cand_n_)
                cudaFreeHost(h_cand_n_);
        }

        float ds_ = 0.0f, inv_ds_ = 0.0f;
        size_t cells_ = 0, blocks_ = 0, slots_ = 0;
        int nbx_ = 0, nby_ = 0, nbz_ = 0;

        unsigned int *d_counts_ = nullptr, *d_bstart_ = nullptr, *d_rank_ = nullptr;
        unsigned int *d_starts_ = nullptr;
        float4 *d_staged_ = nullptr, *d_sorted_ = nullptr;
        unsigned char *d_block_ = nullptr;
        int *d_cand_ = nullptr;
        unsigned int *d_cand_n_ = nullptr, *h_cand_n_ = nullptr;
        void *d_scan_tmp_ = nullptr;
        size_t scan_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(particle_sdf_ref, m)
{
    m.doc() = "pybind11 + CUDA: signed distance field from a union of particle spheres";

    py::class_<ref_impl::ParticleSdf>(m, "ParticleSdf")
        .def(py::init<>())
        .def("input", &ref_impl::ParticleSdf::input,
             py::arg("par_p"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"),
             "Input the particle positions par_p, the cell resolution and "
             "len_y (ds = len_y / res_y), copy the array to the device, keep "
             "the scalars, and allocate.")
        .def("exec", &ref_impl::ParticleSdf::exec,
             "Build the signed distance field on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::ParticleSdf::output,
             py::arg("o_sdf"),
             "Output the clamped signed distance field back into a numpy "
             "array.");
}
