#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

// One APIC step on a MAC grid:
//   P2G    particles are bucketed into tiles and scattered (mass and affine momentum) into
//          shared memory per tile; the same tiles build phi (squared distances, atomicMin);
//   grid   momentum / mass, gravity on y, wall normals zeroed (k_split);
//   solve  fluid mask and diagonal from phi (ghost-fluid 1/theta weights), divergence rhs,
//          then PCG with a geometric multigrid V-cycle (red-black Gauss-Seidel) preconditioner;
//   G2P    per field: the pressure correction is written into a 2x2x2-bricked copy, which is
//          gathered: velocity, and C = B D^-1, which for the linear kernel is the gradient of
//          the trilinear interpolant; then advection.

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err_ = (call);                                                           \
        if (err_ != cudaSuccess)                                                             \
            throw std::runtime_error(std::string("CUDA error at " __FILE__ ":") +            \
                                     std::to_string(__LINE__) + " : " +                      \
                                     cudaGetErrorString(err_));                              \
    } while (0)

// Launch shapes and multigrid parameters.
static constexpr int TB = 512;            // block size of the grid-wide kernels
static constexpr int SMOOTH_PRE = 2;      // red-black sweeps before restriction
static constexpr int SMOOTH_POST = 2;     // and after prolongation
static constexpr int BOTTOM_SWEEPS = 8;   // sweeps on the coarsest level
static constexpr int MIN_COARSE = 16;     // stop coarsening below this extent
static constexpr float RSCALE = 0.5f;     // restriction scale
static constexpr int SUMB = 256;          // blocks of the first reduction pass
static constexpr int G2P_BPSM = 2;        // G2P blocks per SM
static constexpr int G2P_BLK = 256;

static inline int ngrid(long long n, int tb) { return (int)((n + tb - 1) / tb); }

static const int TSX = 2, TSY = 4, TSZ = 16;
static const int LX = TSX + 2, LY = TSY + 2, LZ = TSZ + 2;
static const int NL = LX * LY * LZ;
static const int P2G_BLOCK = 256;
static const int SREC = 4;

struct TileDims { int nx, ny, nz; };

__device__ __forceinline__ int3 cell_ijk(float gx, float gy, float gz, int rx, int ry, int rz) {
    int3 c;
    c.x = min(max((int)floorf(gx), 0), rx - 1);
    c.y = min(max((int)floorf(gy), 0), ry - 1);
    c.z = min(max((int)floorf(gz), 0), rz - 1);
    return c;
}

__device__ __forceinline__ int tile_of_ijk(int3 c, TileDims td) {
    return ((c.x / TSX) * td.ny + (c.y / TSY)) * td.nz + (c.z / TSZ);
}

__global__ void k_tile_histogram(const float* __restrict__ px, const float* __restrict__ py,
                                 const float* __restrict__ pz, int n, float inv_ds, int rx, int ry,
                                 int rz, TileDims td, unsigned int* __restrict__ counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int3 c = cell_ijk(px[i] * inv_ds, py[i] * inv_ds, pz[i] * inv_ds, rx, ry, rz);
    atomicAdd(&counts[tile_of_ijk(c, td)], 1u);
}

__global__ void k_tile_bucket(const float* __restrict__ px, const float* __restrict__ py,
                              const float* __restrict__ pz, const float* __restrict__ vx,
                              const float* __restrict__ vy, const float* __restrict__ vz, int n,
                              float inv_ds, int rx, int ry, int rz, TileDims td,
                              const float* __restrict__ pc, unsigned int* __restrict__ cursor,
                              float4* __restrict__ spos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gx = px[i] * inv_ds, gy = py[i] * inv_ds, gz = pz[i] * inv_ds;
    const int3 c = cell_ijk(gx, gy, gz, rx, ry, rz);
    const unsigned int dst = atomicAdd(&cursor[tile_of_ijk(c, td)], 1u);
    spos[SREC * dst] = make_float4(px[i], py[i], pz[i], vx[i]);
    spos[SREC * dst + 1] = make_float4(vy[i], vz[i], pc[i], pc[n + i]);
    spos[SREC * dst + 2] = make_float4(pc[2 * n + i], pc[3 * n + i], pc[4 * n + i],
                                       pc[5 * n + i]);
    spos[SREC * dst + 3] = make_float4(pc[6 * n + i], pc[7 * n + i], pc[8 * n + i], 0.0f);
}

__device__ __forceinline__ void scatter_shared(float* __restrict__ mass, float* __restrict__ mom,
                                               float lx, float ly, float lz, float val, float c0,
                                               float c1, float c2) {
    lx = fminf(fmaxf(lx, -2.0f), (float)(LX + 1));
    ly = fminf(fmaxf(ly, -2.0f), (float)(LY + 1));
    lz = fminf(fmaxf(lz, -2.0f), (float)(LZ + 1));
    const float bx = floorf(lx), by = floorf(ly), bz = floorf(lz);
    const int i = (int)bx, j = (int)by, k = (int)bz;
    const float tx = lx - bx, ty = ly - by, tz = lz - bz;
    const float wx[2] = {1.0f - tx, tx};
    const float wy[2] = {1.0f - ty, ty};
    const float wz[2] = {1.0f - tz, tz};
#pragma unroll
    for (int dx = 0; dx < 2; ++dx) {
        const int ii = i + dx;
        if (ii < 0 || ii >= LX) continue;
#pragma unroll
        for (int dy = 0; dy < 2; ++dy) {
            const int jj = j + dy;
            if (jj < 0 || jj >= LY) continue;
            const float wxy = wx[dx] * wy[dy];
            const int base = (ii * LY + jj) * LZ;
#pragma unroll
            for (int dz = 0; dz < 2; ++dz) {
                const int kk = k + dz;
                if (kk < 0 || kk >= LZ) continue;
                const float w = wxy * wz[dz];
                const float a = val + c0 * (dx - tx) + c1 * (dy - ty) + c2 * (dz - tz);
                atomicAdd(mass + base + kk, w);
                atomicAdd(mom + base + kk, w * a);
            }
        }
    }
}

__global__ __launch_bounds__(P2G_BLOCK) void k_p2g_shared(
    const float4* __restrict__ sp, const unsigned int* __restrict__ starts,
    const unsigned int* __restrict__ counts, float* __restrict__ mass_x,
    float* __restrict__ mom_x, float* __restrict__ mass_y, float* __restrict__ mom_y,
    float* __restrict__ mass_z, float* __restrict__ mom_z, int rx, int ry, int rz, TileDims td,
    float inv_ds, float ds) {
    __shared__ float sh[6 * NL];

    const int t = blockIdx.x;
    const unsigned int cnt = counts[t];
    if (cnt == 0u) return;
    const unsigned int st = starts[t];

    for (int i = threadIdx.x; i < 6 * NL; i += blockDim.x) sh[i] = 0.0f;
    __syncthreads();

    const int tz = t % td.nz;
    const int ty = (t / td.nz) % td.ny;
    const int tx = t / (td.nz * td.ny);
    const float ox = (float)(tx * TSX - 1);
    const float oy = (float)(ty * TSY - 1);
    const float oz = (float)(tz * TSZ - 1);

    for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
        const float4 a = sp[SREC * (st + p)];
        const float4 b = sp[SREC * (st + p) + 1];
        const float4 c = sp[SREC * (st + p) + 2];
        const float4 d = sp[SREC * (st + p) + 3];
        const float gx = a.x * inv_ds - ox, gy = a.y * inv_ds - oy, gz = a.z * inv_ds - oz;
        scatter_shared(sh, sh + NL, gx, gy - 0.5f, gz - 0.5f, a.w, ds * b.z, ds * b.w,
                       ds * c.x);
        scatter_shared(sh + 2 * NL, sh + 3 * NL, gx - 0.5f, gy, gz - 0.5f, b.x, ds * c.y,
                       ds * c.z, ds * c.w);
        scatter_shared(sh + 4 * NL, sh + 5 * NL, gx - 0.5f, gy - 0.5f, gz, b.y, ds * d.x,
                       ds * d.y, ds * d.z);
    }
    __syncthreads();

    const int bx = tx * TSX - 1, by = ty * TSY - 1, bz = tz * TSZ - 1;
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

__global__ void k_split(const float* __restrict__ mass, const float* __restrict__ mom,
                        float* __restrict__ after, int dx, int dy, int dz, int axis,
                        float dgdt) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)dx * dy * dz;
    if (t >= tot) return;
    const int k = (int)(t % dz);
    const int j = (int)((t / dz) % dy);
    const int i = (int)(t / ((long long)dz * dy));

    const float m = mass[t];
    const float v = (m > 0.0f) ? mom[t] / m : 0.0f;

    float w = v;
    if (axis == 1 && m > 0.0f) w -= dgdt;
    const int idx = (axis == 0) ? i : (axis == 1 ? j : k);
    const int last = (axis == 0) ? dx - 1 : (axis == 1 ? dy - 1 : dz - 1);
    if (idx == 0 || idx == last) w = 0.0f;
    after[t] = w;
}

#define PHI_R 0.8660254f
#define PHI_REACH (PHI_R + 1.0f)
#define PHI_CAP2 (PHI_REACH * PHI_REACH)
#define THETA_MIN 0.01f

static const int SH = 2;
static const int SX = TSX + 2 * SH, SY = TSY + 2 * SH, SZ = TSZ + 2 * SH;
static const int NS = SX * SY * SZ;

__global__ void k_phi_fill(float* __restrict__ d2, long long n) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) d2[t] = PHI_CAP2;
}

__device__ __forceinline__ void axis_range(float g, int& lo, int& hi) {
    lo = (int)ceilf(g - PHI_REACH - 0.5f);
    hi = (int)floorf(g + PHI_REACH - 0.5f);
}

__device__ __forceinline__ void sdf_scatter(unsigned int* __restrict__ sh, float gx, float gy,
                                            float gz, int ox, int oy, int oz) {
    int ilo, ihi, jlo, jhi, klo, khi;
    axis_range(gx, ilo, ihi);
    axis_range(gy, jlo, jhi);
    axis_range(gz, klo, khi);
    for (int i = ilo; i <= ihi; ++i) {
        const int li = i - ox;
        if (li < 0 || li >= SX) continue;
        const float dx = gx - ((float)i + 0.5f);
        for (int j = jlo; j <= jhi; ++j) {
            const int lj = j - oy;
            if (lj < 0 || lj >= SY) continue;
            const float dy = gy - ((float)j + 0.5f);
            const float dxy = dx * dx + dy * dy;
            if (dxy >= PHI_CAP2) continue;
            // only the k whose centre can be within reach (padded; the test below decides)
            const float h = sqrtf(PHI_CAP2 - dxy) + 1e-3f;
            const int k0 = max(klo, (int)ceilf(gz - 0.5f - h));
            const int k1 = min(khi, (int)floorf(gz - 0.5f + h));
            for (int k = k0; k <= k1; ++k) {
                const int lk = k - oz;
                if (lk < 0 || lk >= SZ) continue;
                const float dz = gz - ((float)k + 0.5f);
                const float d2 = dxy + dz * dz;
                if (d2 < PHI_CAP2)
                    atomicMin(sh + (li * SY + lj) * SZ + lk, __float_as_uint(d2));
            }
        }
    }
}

__global__ __launch_bounds__(P2G_BLOCK) void k_sdf(const float4* __restrict__ sp,
                                                   const unsigned int* __restrict__ starts,
                                                   const unsigned int* __restrict__ counts,
                                                   float* __restrict__ d2, int rx, int ry, int rz,
                                                   TileDims td, float inv_ds) {
    __shared__ unsigned int sh[NS];
    const int t = blockIdx.x;
    const unsigned int cnt = counts[t];
    if (cnt == 0u) return;
    const size_t st = starts[t];
    const unsigned int cap = __float_as_uint(PHI_CAP2);
    for (int i = threadIdx.x; i < NS; i += blockDim.x) sh[i] = cap;
    __syncthreads();

    const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
    const int ox = tx * TSX - SH, oy = ty * TSY - SH, oz = tz * TSZ - SH;
    for (unsigned int i = threadIdx.x; i < cnt; i += blockDim.x) {
        const float4 q = sp[SREC * (st + i)];
        sdf_scatter(sh, q.x * inv_ds, q.y * inv_ds, q.z * inv_ds, ox, oy, oz);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < NS; i += blockDim.x) {
        const unsigned int u = sh[i];
        if (u >= cap) continue;
        const int lk = i % SZ, lj = (i / SZ) % SY, li = i / (SZ * SY);
        const int ci = ox + li, cj = oy + lj, ck = oz + lk;
        if (ci < 0 || ci >= rx || cj < 0 || cj >= ry || ck < 0 || ck >= rz) continue;
        atomicMin((unsigned int*)d2 + (((long long)ci * ry + cj) * rz + ck), u);
    }
}

__global__ void k_phi_finish(float* __restrict__ phi, long long n, float ds) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) phi[t] = (sqrtf(phi[t]) - PHI_R) * ds;
}

__device__ __forceinline__ float face_w(float pc, float pa) {
    return __frcp_rn(fmaxf(pc / (pc - pa), THETA_MIN));
}

__device__ __forceinline__ float ghost_q(float pc, float pa, float qc) {
    return qc * (1.0f - face_w(pc, pa));
}

#define MASK_FLUID 0x80u

__global__ void k_build_mask(const float* __restrict__ phi, unsigned char* __restrict__ mask,
                             float* __restrict__ diag, int nx, int ny, int nz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)nx * ny * nz;
    if (t >= tot) return;
    const int k = (int)(t % nz);
    const int j = (int)((t / nz) % ny);
    const int i = (int)(t / ((long long)nz * ny));

    const float pc = phi[t];
    if (!(pc < 0.0f)) { mask[t] = 0u; diag[t] = 0.0f; return; }

    const long long sx = (long long)ny * nz;
    unsigned int m = MASK_FLUID;
    float d = 0.0f;
    if (i > 0)      { const float pa = phi[t - sx]; if (pa < 0.0f) { m |= 1u;  d += 1.0f; } else d += face_w(pc, pa); }
    if (i < nx - 1) { const float pa = phi[t + sx]; if (pa < 0.0f) { m |= 2u;  d += 1.0f; } else d += face_w(pc, pa); }
    if (j > 0)      { const float pa = phi[t - nz]; if (pa < 0.0f) { m |= 4u;  d += 1.0f; } else d += face_w(pc, pa); }
    if (j < ny - 1) { const float pa = phi[t + nz]; if (pa < 0.0f) { m |= 8u;  d += 1.0f; } else d += face_w(pc, pa); }
    if (k > 0)      { const float pa = phi[t - 1];  if (pa < 0.0f) { m |= 16u; d += 1.0f; } else d += face_w(pc, pa); }
    if (k < nz - 1) { const float pa = phi[t + 1];  if (pa < 0.0f) { m |= 32u; d += 1.0f; } else d += face_w(pc, pa); }
    mask[t] = (unsigned char)m;
    diag[t] = d;
}

__global__ void k_coarsen(const float* __restrict__ fine, float* __restrict__ coarse, int nx,
                          int ny, int nz, int cx, int cy, int cz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)cx * cy * cz;
    if (t >= tot) return;
    const int k = (int)(t % cz);
    const int j = (int)((t / cz) % cy);
    const int i = (int)(t / ((long long)cz * cy));
    float f = 3.4e38f;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int ii = 2 * i + a;
        if (ii >= nx) continue;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int jj = 2 * j + b;
            if (jj >= ny) continue;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kk = 2 * k + c;
                if (kk >= nz) continue;
                f = fminf(f, fine[((long long)ii * ny + jj) * nz + kk]);
            }
        }
    }
    coarse[t] = f;
}

__global__ void k_rhs(const float* __restrict__ ux, const float* __restrict__ uy,
                      const float* __restrict__ uz, const unsigned char* __restrict__ mask,
                      float* __restrict__ b, int rx, int ry, int rz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)rx * ry * rz;
    if (t >= tot) return;
    if (!(mask[t] & MASK_FLUID)) { b[t] = 0.0f; return; }
    const int k = (int)(t % rz);
    const int j = (int)((t / rz) % ry);
    const int i = (int)(t / ((long long)rz * ry));
    const long long ix = ((long long)i * ry + j) * rz + k;
    const long long iy = ((long long)i * (ry + 1) + j) * rz + k;
    const long long iz = ((long long)i * ry + j) * (rz + 1) + k;
    const float d = (ux[ix + (long long)ry * rz] - ux[ix]) + (uy[iy + rz] - uy[iy]) +
                    (uz[iz + 1] - uz[iz]);
    b[t] = -d;
}

__device__ __forceinline__ float apply_row(const float* __restrict__ x,
                                           const float* __restrict__ diag, unsigned int m,
                                           long long t, long long sx, int nz) {
    float s = 0.0f;
    if (m & 1u) s += x[t - sx];
    if (m & 2u) s += x[t + sx];
    if (m & 4u) s += x[t - nz];
    if (m & 8u) s += x[t + nz];
    if (m & 16u) s += x[t - 1];
    if (m & 32u) s += x[t + 1];
    return diag[t] * x[t] - s;
}


__global__ void k_chunk_flags(const unsigned char* __restrict__ mask,
                              unsigned char* __restrict__ flag, long long n) {
    const long long base = (long long)blockIdx.x * blockDim.x;
    const long long t = base + threadIdx.x;
    __shared__ int any;
    if (threadIdx.x == 0) any = 0;
    __syncthreads();
    if (t < n && (mask[t] & MASK_FLUID)) any = 1;
    __syncthreads();
    if (threadIdx.x == 0) flag[blockIdx.x] = (unsigned char)any;
}

__global__ void k_matvec(const float* __restrict__ x, const unsigned char* __restrict__ mask,
                         const float* __restrict__ diag, float* __restrict__ y, int nx, int ny,
                         int nz,
                         const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)nx * ny * nz;
    if (t >= tot) return;
    const unsigned int m = mask[t];
    y[t] = (m & MASK_FLUID) ? apply_row(x, diag, m, t, (long long)ny * nz, nz) : 0.0f;
}

// One colour of a red-black Gauss-Seidel sweep. MODE 0: plain. MODE 1: x is known to be zero
// on entry (the first sweep of a V-cycle level), so the swept colour is b / diag and every other
// cell of the chunk is written zero. MODE 2: the coarse correction cx has not been added to x
// yet; it is added to each neighbour on the fly. Because a Gauss-Seidel update overwrites a cell
// from its neighbours alone, sweeping colour 1 this way and then colour 0 equals prolongation
// followed by the two sweeps.
template <int MODE>
__global__ void k_smooth(float* __restrict__ x, const float* __restrict__ b,
                         const unsigned char* __restrict__ mask, const float* __restrict__ diag,
                         int nx, int ny, int nz, int color,
                         const unsigned char* __restrict__ flag, const float* __restrict__ cx,
                         int cy_n, int cz_n) {
    if (!flag[blockIdx.x]) return;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)nx * ny * nz;
    if (t >= tot) return;
    const unsigned int m = mask[t];
    const int k = (int)(t % nz);
    const int j = (int)((t / nz) % ny);
    const int i = (int)(t / ((long long)nz * ny));
    const bool mine = (m & MASK_FLUID) && ((i + j + k) & 1) == color;
    if (MODE == 1) {
        x[t] = mine ? b[t] * __frcp_rn(diag[t]) : 0.0f;
        return;
    }
    if (!mine) return;
    const long long sx = (long long)ny * nz;
    float s = 0.0f;
    if (MODE == 2) {
        const long long ci = (long long)(i >> 1), cj = j >> 1, ck = k >> 1;
        const long long c0 = (ci * cy_n + cj) * cz_n + ck;
        if (m & 1u) s += x[t - sx] + cx[((long long)((i - 1) >> 1) * cy_n + cj) * cz_n + ck];
        if (m & 2u) s += x[t + sx] + cx[((long long)((i + 1) >> 1) * cy_n + cj) * cz_n + ck];
        if (m & 4u) s += x[t - nz] + cx[(ci * cy_n + ((j - 1) >> 1)) * cz_n + ck];
        if (m & 8u) s += x[t + nz] + cx[(ci * cy_n + ((j + 1) >> 1)) * cz_n + ck];
        if (m & 16u) s += x[t - 1] + cx[c0 - ck + ((k - 1) >> 1)];
        if (m & 32u) s += x[t + 1] + cx[c0 - ck + ((k + 1) >> 1)];
    } else {
        if (m & 1u) s += x[t - sx];
        if (m & 2u) s += x[t + sx];
        if (m & 4u) s += x[t - nz];
        if (m & 8u) s += x[t + nz];
        if (m & 16u) s += x[t - 1];
        if (m & 32u) s += x[t + 1];
    }
    x[t] = (b[t] + s) * __frcp_rn(diag[t]);
}

__global__ void k_restrict(const float* __restrict__ x, const float* __restrict__ b,
                           const unsigned char* __restrict__ mask, const float* __restrict__ diag,
                           float* __restrict__ cb, float* __restrict__ cx, int nx, int ny, int nz,
                           int cx_n, int cy_n, int cz_n,
                           const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)cx_n * cy_n * cz_n;
    if (t >= tot) return;
    const int k = (int)(t % cz_n);
    const int j = (int)((t / cz_n) % cy_n);
    const int i = (int)(t / ((long long)cz_n * cy_n));
    const long long sx = (long long)ny * nz;
    float s = 0.0f;
#pragma unroll
    for (int a = 0; a < 2; ++a) {
        const int ii = 2 * i + a;
        if (ii >= nx) continue;
#pragma unroll
        for (int bb = 0; bb < 2; ++bb) {
            const int jj = 2 * j + bb;
            if (jj >= ny) continue;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int kk = 2 * k + c;
                if (kk >= nz) continue;
                const long long f = ((long long)ii * ny + jj) * nz + kk;
                const unsigned int m = mask[f];
                if (m & MASK_FLUID) s += b[f] - apply_row(x, diag, m, f, sx, nz);
            }
        }
    }
    cb[t] = RSCALE * s;
    cx[t] = 0.0f;
}

__global__ __launch_bounds__(512) void k_bottom(float* __restrict__ x, const float* __restrict__ b,
                                                const unsigned char* __restrict__ mask,
                                                const float* __restrict__ diag, int nx,
                                                int ny, int nz, int sweeps) {
    const long long tot = (long long)nx * ny * nz;
    const long long sx = (long long)ny * nz;
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (long long t = threadIdx.x; t < tot; t += blockDim.x) {
                const unsigned int m = mask[t];
                if (!(m & MASK_FLUID)) continue;
                const int k = (int)(t % nz);
                const int j = (int)((t / nz) % ny);
                const int i = (int)(t / ((long long)nz * ny));
                if (((i + j + k) & 1) != color) continue;
                float acc = 0.0f;
                if (m & 1u) acc += x[t - sx];
                if (m & 2u) acc += x[t + sx];
                if (m & 4u) acc += x[t - nz];
                if (m & 8u) acc += x[t + nz];
                if (m & 16u) acc += x[t - 1];
                if (m & 32u) acc += x[t + 1];
                x[t] = (b[t] + acc) * __frcp_rn(diag[t]);
            }
            __syncthreads();
        }
    }
}




__global__ void k_dot_partial(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ part, long long n,
                              const unsigned char* __restrict__ flag) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    if (!flag[blockIdx.x]) {
        if (threadIdx.x == 0) part[blockIdx.x] = 0.0f;
        return;
    }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const float s = (i < n) ? a[i] * b[i] : 0.0f;
    const float r = BR(tmp).Sum(s);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

__global__ void k_sum(const float* __restrict__ part, float* __restrict__ out, int n) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    float s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        s += part[i];
    const float r = BR(tmp).Sum(s);
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}

__global__ void k_matvec_dot(const float* __restrict__ x, const unsigned char* __restrict__ mask,
                             const float* __restrict__ diag,
                             float* __restrict__ y, int nx, int ny, int nz,
                             const unsigned char* __restrict__ flag, float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    if (!flag[blockIdx.x]) {
        if (threadIdx.x == 0) part[blockIdx.x] = 0.0f;
        return;
    }
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long tot = (long long)nx * ny * nz;
    float v = 0.0f, d = 0.0f;
    if (t < tot) {
        const unsigned int m = mask[t];
        v = (m & MASK_FLUID) ? apply_row(x, diag, m, t, (long long)ny * nz, nz) : 0.0f;
        y[t] = v;
        d = v * x[t];
    }
    const float r = BR(tmp).Sum(d);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

__global__ void k_divide(float* __restrict__ out, const float* __restrict__ num,
                         const float* __restrict__ den) {
    *out = *num / (*den + 1e-30f);
}

__global__ void k_axpy_dev(float* __restrict__ y, float sign, const float* __restrict__ a,
                           const float* __restrict__ x, long long n,
                           const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sign * (*a) * x[i];
}

__global__ void k_axpy_dot_dev(float* __restrict__ y, float sign, const float* __restrict__ a,
                               const float* __restrict__ x, long long n,
                               const unsigned char* __restrict__ flag,
                               float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    if (!flag[blockIdx.x]) {
        if (threadIdx.x == 0) part[blockIdx.x] = 0.0f;
        return;
    }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (i < n) { v = y[i] + sign * (*a) * x[i]; y[i] = v; }
    const float r = BR(tmp).Sum(v * v);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

__global__ void k_xpay_dev(float* __restrict__ y, const float* __restrict__ a,
                           const float* __restrict__ x, long long n,
                           const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + (*a) * y[i];
}

__global__ void k_xpay(float* __restrict__ y, float a, const float* __restrict__ x, long long n,
                           const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + a * y[i];
}

__global__ void k_copy(float* __restrict__ y, const float* __restrict__ x, long long n,
                           const unsigned char* __restrict__ flag) {
    if (!flag[blockIdx.x]) return;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}


// G2P reads each field from a copy stored in 2x2x2 bricks, so a particle's stencil touches
// few sectors.
static constexpr int SWL = 1;
static constexpr int SWT = 1 << SWL;
static constexpr int SWM = SWT - 1;
static constexpr int SWN = SWT * SWT * SWT;

struct SwDims { int nx, ny, nz, ty, tz; };

__device__ __forceinline__ long long sw_idx(int i, int j, int k, SwDims d) {
    return ((((long long)(i >> SWL) * d.ty + (j >> SWL)) * d.tz + (k >> SWL)) << (3 * SWL)) +
           ((i & SWM) << (2 * SWL)) + ((j & SWM) << SWL) + (k & SWM);
}

// Pressure correction of one field, written straight into that field's bricked copy (the
// layout G2P reads), padding included. Across a face with at least one fluid cell,
// u -= q_hi - q_lo, an air cell taking the ghost value its fluid neighbour gives it; wall faces
// and faces between two air cells keep their value.
__global__ void k_correct_sw(const float* __restrict__ u, float* __restrict__ dst,
                             const float* __restrict__ q, const unsigned char* __restrict__ mask,
                             const float* __restrict__ phi, SwDims d, int axis, int rx, int ry,
                             int rz) {
    const int t = blockIdx.x;
    const int tj = t % d.ty, ti = t / d.ty;
    for (int v = threadIdx.x; v < SWN * d.tz; v += blockDim.x) {
        const int tk = v / SWN, w = v % SWN;
        const int i = ti * SWT + (w >> (2 * SWL)), j = tj * SWT + ((w >> SWL) & SWM);
        const int k = tk * SWT + (w & SWM);
        float val = 0.0f;
        if (i < d.nx && j < d.ny && k < d.nz) {
            val = u[((long long)i * d.ny + j) * d.nz + k];
            const int idx = (axis == 0) ? i : (axis == 1 ? j : k);
            const int last = (axis == 0) ? d.nx - 1 : (axis == 1 ? d.ny - 1 : d.nz - 1);
            if (idx != 0 && idx != last) {
                const long long hi = ((long long)i * ry + j) * rz + k;
                const long long lo = hi - ((axis == 0) ? (long long)ry * rz : (axis == 1 ? rz : 1));
                const unsigned int mh = mask[hi], ml = mask[lo];
                if ((mh | ml) & MASK_FLUID) {
                    const float ph = phi[hi], pl = phi[lo];
                    const float qh = (mh & MASK_FLUID) ? q[hi] : ghost_q(pl, ph, q[lo]);
                    const float ql = (ml & MASK_FLUID) ? q[lo] : ghost_q(ph, pl, q[hi]);
                    val -= qh - ql;
                }
            }
        }
        dst[(((long long)ti * d.ty + tj) * d.tz + tk) * SWN + w] = val;
    }
}

__device__ __forceinline__ float gather_row_sw(const float* __restrict__ f, float tx, float ty,
                                               float tz, SwDims d, float inv_ds,
                                               float* __restrict__ crow) {
    const float bx = floorf(tx), by = floorf(ty), bz = floorf(tz);
    int i0 = (int)bx, j0 = (int)by, k0 = (int)bz;
    const float fx = tx - bx, fy = ty - by, fz = tz - bz;
    i0 = min(max(i0, 0), d.nx - 2);
    j0 = min(max(j0, 0), d.ny - 2);
    k0 = min(max(k0, 0), d.nz - 2);
    const float c000 = f[sw_idx(i0, j0, k0, d)], c001 = f[sw_idx(i0, j0, k0 + 1, d)];
    const float c010 = f[sw_idx(i0, j0 + 1, k0, d)], c011 = f[sw_idx(i0, j0 + 1, k0 + 1, d)];
    const float c100 = f[sw_idx(i0 + 1, j0, k0, d)], c101 = f[sw_idx(i0 + 1, j0, k0 + 1, d)];
    const float c110 = f[sw_idx(i0 + 1, j0 + 1, k0, d)];
    const float c111 = f[sw_idx(i0 + 1, j0 + 1, k0 + 1, d)];

    const float z0 = c000 + fz * (c001 - c000);
    const float z1 = c010 + fz * (c011 - c010);
    const float z2 = c100 + fz * (c101 - c100);
    const float z3 = c110 + fz * (c111 - c110);
    const float y0 = z0 + fy * (z1 - z0), y1 = z2 + fy * (z3 - z2);
    crow[0] = (y1 - y0) * inv_ds;
    const float t0 = z0 + fx * (z2 - z0), t1 = z1 + fx * (z3 - z1);
    crow[1] = (t1 - t0) * inv_ds;
    const float a0 = c000 + fy * (c010 - c000), a1 = c100 + fy * (c110 - c100);
    const float b0 = c001 + fy * (c011 - c001), b1 = c101 + fy * (c111 - c101);
    crow[2] = ((b0 + fx * (b1 - b0)) - (a0 + fx * (a1 - a0))) * inv_ds;
    return y0 + fx * (y1 - y0);
}

template <int C>
__global__ void k_g2p_comp(const float* __restrict__ px, const float* __restrict__ py,
                           const float* __restrict__ pz, const float* __restrict__ f,
                           SwDims d, int n, float inv_ds, float dt,
                           float* __restrict__ op, float* __restrict__ ou,
                           float* __restrict__ oc) {
    for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n;
         p += gridDim.x * blockDim.x) {
        const float x = px[p], y = py[p], z = pz[p];
        const float gx = x * inv_ds, gy = y * inv_ds, gz = z * inv_ds;
        float crow[3];
        const float u = gather_row_sw(f, C == 0 ? gx : gx - 0.5f, C == 1 ? gy : gy - 0.5f,
                                      C == 2 ? gz : gz - 0.5f, d, inv_ds, crow);
        const float self = (C == 0) ? x : ((C == 1) ? y : z);
        op[(long long)C * n + p] = self + dt * u;
        ou[(long long)C * n + p] = u;
        oc[(long long)(3 * C + 0) * n + p] = crow[0];
        oc[(long long)(3 * C + 1) * n + p] = crow[1];
        oc[(long long)(3 * C + 2) * n + p] = crow[2];
    }
}

namespace ref_impl {

struct Level {
    int nx = 0, ny = 0, nz = 0;
    long long n = 0;
    float* phi = nullptr;
    unsigned char* mask = nullptr;
    float* diag = nullptr;
    unsigned char* flag = nullptr;
    int nchunk = 0;
    float* x = nullptr;
    float* b = nullptr;
};

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    class Apic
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
                   float len_y,
                   float dt,
                   float gravity,
                   float tol)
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
            dt_ = dt;
            gravity_ = gravity;
            tol_ = tol;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_c_, 3 * pbytes), "cudaMalloc par_c");
            ck(cudaMalloc(&d_o_p_, pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_c_, 3 * pbytes), "cudaMalloc o_c");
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
        // arrays, of shape (3, num_particles), (3, num_particles) and
        // (3, 3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_c)
        {
            auto bp = o_p.request(), bu = o_u.request(), bc = o_c.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bc.ndim != 3 || bc.shape[0] != 3 || bc.shape[1] != 3 || bc.shape[2] != num_particles_)
                throw std::runtime_error("o_c must have shape (3, 3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, bytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bc.ptr, d_o_c_, 3 * bytes, cudaMemcpyDeviceToHost), "D2H o_c");
        }

        ~Apic()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_c_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_c_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f, dt_ = 0.0f, gravity_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_u: float32,
        // (3, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;

        // Input device buffer, laid out exactly as par_c: float32,
        // (3, 3, num_particles), row-major. compute() may overwrite it.
        float *d_par_c_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_u and o_c: float32,
        // (3, num_particles), (3, num_particles) and (3, 3, num_particles),
        // row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_u_ = nullptr;
        float *d_o_c_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            rx_ = res_x_; ry_ = res_y_; rz_ = res_z_;
            n_ = num_particles_;
            ds_ = len_y_ / (float)res_y_;
            inv_ds_ = (float)res_y_ / len_y_;

            cnt_[0] = (long long)(rx_ + 1) * ry_ * rz_;
            cnt_[1] = (long long)rx_ * (ry_ + 1) * rz_;
            cnt_[2] = (long long)rx_ * ry_ * (rz_ + 1);
            ncell_ = (long long)rx_ * ry_ * rz_;

            {
                const int dimx[3] = {rx_ + 1, rx_, rx_};
                const int dimy[3] = {ry_, ry_ + 1, ry_};
                const int dimz[3] = {rz_, rz_, rz_ + 1};
                for (int f = 0; f < 3; ++f) {
                    sw_[f].nx = dimx[f]; sw_[f].ny = dimy[f]; sw_[f].nz = dimz[f];
                    sw_[f].ty = (dimy[f] + SWT - 1) / SWT;
                    sw_[f].tz = (dimz[f] + SWT - 1) / SWT;
                    const long long tn = (long long)((dimx[f] + SWT - 1) / SWT) * sw_[f].ty *
                                         sw_[f].tz * SWN;
                    // the mass accumulator is free after k_split and is reused
                    // for the bricked copy of the corrected field
                    CUDA_CHECK(cudaMalloc(&d_mass_[f], sizeof(float) * std::max(cnt_[f], tn)));
                    CUDA_CHECK(cudaMalloc(&d_u_[f], sizeof(float) * cnt_[f]));
                }
            }
            { cudaDeviceProp pr; CUDA_CHECK(cudaGetDeviceProperties(&pr, 0));
              sm_count_ = pr.multiProcessorCount; }
            CUDA_CHECK(cudaMalloc(&d_phi_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_mask_, ncell_));
            CUDA_CHECK(cudaMalloc(&d_diag_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_q_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_r_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_p_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_ap_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_z_, sizeof(float) * ncell_));
            CUDA_CHECK(cudaMalloc(&d_b_, sizeof(float) * ncell_));

            td_.nx = (rx_ + TSX - 1) / TSX;
            td_.ny = (ry_ + TSY - 1) / TSY;
            td_.nz = (rz_ + TSZ - 1) / TSZ;
            num_tiles_ = td_.nx * td_.ny * td_.nz;
            CUDA_CHECK(cudaMalloc(&d_counts_, sizeof(unsigned int) * num_tiles_));
            CUDA_CHECK(cudaMalloc(&d_starts_, sizeof(unsigned int) * num_tiles_));
            CUDA_CHECK(cudaMalloc(&d_cursor_, sizeof(unsigned int) * num_tiles_));
            // a size query only: with a null buffer cub launches nothing
            cub_bytes_ = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, cub_bytes_, d_counts_, d_starts_, num_tiles_);
            CUDA_CHECK(cudaMalloc(&d_cub_, cub_bytes_));

            nblk_ = ngrid(ncell_, TB);
            CUDA_CHECK(cudaMalloc(&d_part_, sizeof(float) * nblk_));
            CUDA_CHECK(cudaMalloc(&d_part2_, sizeof(float) * SUMB));
            CUDA_CHECK(cudaMalloc(&d_scalar_, sizeof(float) * 8));
            d_nb2_ = d_scalar_; d_rz_ = d_scalar_ + 1; d_rz2_ = d_scalar_ + 2;
            d_pap_ = d_scalar_ + 3; d_rr_ = d_scalar_ + 4; d_alpha_ = d_scalar_ + 5;
            d_beta_ = d_scalar_ + 6;

            BuildLevels();

            if (n_ <= 0) return;
            CUDA_CHECK(cudaMalloc(&d_spos_, sizeof(float4) * SREC * (size_t)n_));
        }

        void compute() { Step(); }

        void release()
        {
            for (int f = 0; f < 3; ++f) {
                cudaFree(d_mass_[f]); d_mass_[f] = nullptr;
                cudaFree(d_u_[f]); d_u_[f] = nullptr;
            }
            cudaFree(d_phi_); d_phi_ = nullptr;
            cudaFree(d_diag_); d_diag_ = nullptr;
            cudaFree(d_mask_); d_mask_ = nullptr;
            cudaFree(d_q_); d_q_ = nullptr;
            cudaFree(d_r_); d_r_ = nullptr;
            cudaFree(d_p_); d_p_ = nullptr;
            cudaFree(d_ap_); d_ap_ = nullptr;
            cudaFree(d_z_); d_z_ = nullptr;
            cudaFree(d_b_); d_b_ = nullptr;
            cudaFree(d_part_); d_part_ = nullptr;
            cudaFree(d_part2_); d_part2_ = nullptr;
            cudaFree(d_scalar_); d_scalar_ = nullptr;
            cudaFree(d_counts_); d_counts_ = nullptr;
            cudaFree(d_starts_); d_starts_ = nullptr;
            cudaFree(d_cursor_); d_cursor_ = nullptr;
            cudaFree(d_cub_); d_cub_ = nullptr;
            cudaFree(d_spos_); d_spos_ = nullptr;
            for (size_t l = 0; l < lv_.size(); ++l) {
                cudaFree(lv_[l].flag);
                if (l == 0) continue;
                cudaFree(lv_[l].phi); cudaFree(lv_[l].mask); cudaFree(lv_[l].diag);
                cudaFree(lv_[l].x); cudaFree(lv_[l].b);
            }
            lv_.clear();
        }

        void Step()
        {
            const int dimx[3] = {rx_ + 1, rx_, rx_};
            const int dimy[3] = {ry_, ry_ + 1, ry_};
            const int dimz[3] = {rz_, rz_, rz_ + 1};

            for (int f = 0; f < 3; ++f) {
                CUDA_CHECK(cudaMemsetAsync(d_mass_[f], 0, sizeof(float) * cnt_[f]));
                CUDA_CHECK(cudaMemsetAsync(d_u_[f], 0, sizeof(float) * cnt_[f]));
            }
            k_phi_fill<<<ngrid(ncell_, TB), TB>>>(d_phi_, ncell_);

            if (n_ > 0) Scatter();

            for (int f = 0; f < 3; ++f)
                k_split<<<ngrid(cnt_[f], TB), TB>>>(d_mass_[f], d_u_[f], d_u_[f], dimx[f], dimy[f],
                                                    dimz[f], f, gravity_ * dt_);

            k_phi_finish<<<ngrid(ncell_, TB), TB>>>(d_phi_, ncell_, ds_);
            k_build_mask<<<ngrid(ncell_, TB), TB>>>(d_phi_, d_mask_, d_diag_, rx_, ry_, rz_);
            k_chunk_flags<<<lv_[0].nchunk, TB>>>(d_mask_, lv_[0].flag, ncell_);
            for (size_t l = 1; l < lv_.size(); ++l) {
                const Level& c = lv_[l];
                const Level& f = lv_[l - 1];
                k_coarsen<<<ngrid(c.n, TB), TB>>>(f.phi, c.phi, f.nx, f.ny, f.nz, c.nx, c.ny, c.nz);
                k_build_mask<<<ngrid(c.n, TB), TB>>>(c.phi, c.mask, c.diag, c.nx, c.ny, c.nz);
                k_chunk_flags<<<c.nchunk, TB>>>(c.mask, c.flag, c.n);
            }

            k_rhs<<<ngrid(ncell_, TB), TB>>>(d_u_[0], d_u_[1], d_u_[2], d_mask_, d_b_, rx_, ry_,
                                             rz_);

            Solve();

            if (n_ > 0) Gather();  // pressure correction + G2P, one field at a time
        }

        void Scatter()
        {
            const float* px = d_par_p_; const float* py = d_par_p_ + n_; const float* pz = d_par_p_ + 2 * n_;
            const float* vx = d_par_u_; const float* vy = d_par_u_ + n_; const float* vz = d_par_u_ + 2 * n_;
            CUDA_CHECK(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * num_tiles_));
            k_tile_histogram<<<ngrid(n_, TB), TB>>>(px, py, pz, n_, inv_ds_, rx_, ry_, rz_, td_,
                                                    d_counts_);
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(d_cub_, cub_bytes_, d_counts_, d_starts_,
                                                     num_tiles_));
            CUDA_CHECK(cudaMemcpyAsync(d_cursor_, d_starts_, sizeof(unsigned int) * num_tiles_,
                                       cudaMemcpyDeviceToDevice));
            k_tile_bucket<<<ngrid(n_, TB), TB>>>(px, py, pz, vx, vy, vz, n_, inv_ds_, rx_, ry_, rz_,
                                                 td_, d_par_c_, d_cursor_, d_spos_);
            k_p2g_shared<<<num_tiles_, P2G_BLOCK>>>(d_spos_, d_starts_, d_counts_, d_mass_[0],
                                                    d_u_[0], d_mass_[1], d_u_[1], d_mass_[2],
                                                    d_u_[2], rx_, ry_, rz_, td_, inv_ds_, ds_);
            k_sdf<<<num_tiles_, P2G_BLOCK>>>(d_spos_, d_starts_, d_counts_, d_phi_, rx_, ry_, rz_,
                                             td_, inv_ds_);
        }

        void Gather()
        {
            int gsz = sm_count_ * G2P_BPSM;
            const int full = ngrid(n_, G2P_BLK);
            if (gsz > full) gsz = full;
            const float* pxp = d_par_p_; const float* pyp = d_par_p_ + n_; const float* pzp = d_par_p_ + 2 * n_;
            for (int f = 0; f < 3; ++f) {
                float* const fb = d_mass_[f];
                k_correct_sw<<<((sw_[f].nx + SWT - 1) / SWT) * sw_[f].ty, 256>>>(
                    d_u_[f], fb, d_q_, d_mask_, d_phi_, sw_[f], f, rx_, ry_, rz_);
                if (f == 0)
                    k_g2p_comp<0><<<gsz, G2P_BLK>>>(pxp, pyp, pzp, fb, sw_[f], n_, inv_ds_, dt_,
                                                    d_o_p_, d_o_u_, d_o_c_);
                else if (f == 1)
                    k_g2p_comp<1><<<gsz, G2P_BLK>>>(pxp, pyp, pzp, fb, sw_[f], n_, inv_ds_, dt_,
                                                    d_o_p_, d_o_u_, d_o_c_);
                else
                    k_g2p_comp<2><<<gsz, G2P_BLK>>>(pxp, pyp, pzp, fb, sw_[f], n_, inv_ds_, dt_,
                                                    d_o_p_, d_o_u_, d_o_c_);
            }
        }

        template <int MODE>
        void Smooth(const Level& L, int color, const Level* C = nullptr) {
            k_smooth<MODE><<<L.nchunk, TB>>>(L.x, L.b, L.mask, L.diag, L.nx, L.ny, L.nz, color,
                                             L.flag, C ? C->x : nullptr, C ? C->ny : 0,
                                             C ? C->nz : 0);
        }

        void Vcycle(size_t l)
        {
            const Level& L = lv_[l];
            if (l + 1 == lv_.size()) {
                k_bottom<<<1, 512>>>(L.x, L.b, L.mask, L.diag, L.nx, L.ny, L.nz, BOTTOM_SWEEPS);
                return;
            }
            const Level& C = lv_[l + 1];
            // x is zero on entry (Precondition / k_restrict leave it so).
            Smooth<1>(L, 0);
            Smooth<0>(L, 1);
            for (int q = 1; q < SMOOTH_PRE; ++q) { Smooth<0>(L, 0); Smooth<0>(L, 1); }
            k_restrict<<<C.nchunk, TB>>>(L.x, L.b, L.mask, L.diag, C.b, C.x, L.nx, L.ny, L.nz, C.nx, C.ny,
                                         C.nz, C.flag);
            Vcycle(l + 1);
            // prolongation folded into the first post-sweep
            Smooth<2>(L, 1, &C);
            Smooth<0>(L, 0);
            for (int q = 1; q < SMOOTH_POST; ++q) { Smooth<0>(L, 1); Smooth<0>(L, 0); }
        }

        void Precondition(float* z, const float* rhs)
        {
            lv_[0].x = z;
            lv_[0].b = const_cast<float*>(rhs);
            // A V-cycle's first sweep writes z over every chunk that holds fluid; a grid too
            // small to coarsen goes straight to k_bottom, which needs z zeroed first.
            if (lv_.size() == 1) CUDA_CHECK(cudaMemsetAsync(z, 0, sizeof(float) * ncell_));
            Vcycle(0);
        }

        void Reduce(float* out)
        {
            k_sum<<<SUMB, TB>>>(d_part_, d_part2_, nblk_);
            k_sum<<<1, TB>>>(d_part2_, out, SUMB);
        }

        float Fetch(const float* d)
        {
            float h = 0.0f;
            CUDA_CHECK(cudaMemcpy(&h, d, sizeof(float), cudaMemcpyDeviceToHost));
            return h;
        }

        void Dot(const float* a, const float* b, float* out)
        {
            k_dot_partial<<<nblk_, TB>>>(a, b, d_part_, ncell_, lv_[0].flag);
            Reduce(out);
        }

        void Solve()
        {
            const int G = lv_[0].nchunk;
            CUDA_CHECK(cudaMemsetAsync(d_q_, 0, sizeof(float) * ncell_));
            Dot(d_b_, d_b_, d_nb2_);
            const float nb2 = Fetch(d_nb2_);
            int iters = 0;
            if (!(nb2 > 0.0f)) return;
            const float nb = sqrtf(nb2);
            const float thresh2 = tol_ * tol_ * nb2;

            k_copy<<<G, TB>>>(d_r_, d_b_, ncell_, lv_[0].flag);
            for (int restart = 0; restart < 4; ++restart) {
                Precondition(d_z_, d_r_);
                k_copy<<<G, TB>>>(d_p_, d_z_, ncell_, lv_[0].flag);
                Dot(d_r_, d_z_, d_rz_);
                for (; iters < 200; ) {
                    k_matvec_dot<<<G, TB>>>(d_p_, d_mask_, d_diag_, d_ap_, rx_, ry_, rz_, lv_[0].flag,
                                            d_part_);
                    Reduce(d_pap_);
                    k_divide<<<1, 1>>>(d_alpha_, d_rz_, d_pap_);
                    k_axpy_dev<<<G, TB>>>(d_q_, 1.0f, d_alpha_, d_p_, ncell_, lv_[0].flag);
                    k_axpy_dot_dev<<<G, TB>>>(d_r_, -1.0f, d_alpha_, d_ap_, ncell_, lv_[0].flag,
                                              d_part_);
                    Reduce(d_rr_);
                    ++iters;
                    if (Fetch(d_rr_) < thresh2) break;
                    Precondition(d_z_, d_r_);
                    Dot(d_r_, d_z_, d_rz2_);
                    k_divide<<<1, 1>>>(d_beta_, d_rz2_, d_rz_);
                    k_xpay_dev<<<G, TB>>>(d_p_, d_beta_, d_z_, ncell_, lv_[0].flag);
                    std::swap(d_rz_, d_rz2_);
                }
                k_matvec<<<G, TB>>>(d_q_, d_mask_, d_diag_, d_ap_, rx_, ry_, rz_, lv_[0].flag);
                k_xpay<<<G, TB>>>(d_ap_, -1.0f, d_b_, ncell_, lv_[0].flag);
                Dot(d_ap_, d_ap_, d_rr_);
                const float resid = sqrtf(Fetch(d_rr_)) / nb;
                if (resid < tol_ || iters >= 200) break;
                k_copy<<<G, TB>>>(d_r_, d_ap_, ncell_, lv_[0].flag);
            }
        }

        void BuildLevels()
        {
            lv_.clear();
            Level l0;
            l0.nx = rx_; l0.ny = ry_; l0.nz = rz_; l0.n = ncell_;
            l0.phi = d_phi_; l0.mask = d_mask_; l0.diag = d_diag_;
            l0.nchunk = ngrid(l0.n, TB);
            CUDA_CHECK(cudaMalloc(&l0.flag, l0.nchunk));
            lv_.push_back(l0);
            while (min(min(lv_.back().nx, lv_.back().ny), lv_.back().nz) >= 2 * MIN_COARSE) {
                const Level& f = lv_.back();
                Level c;
                c.nx = (f.nx + 1) / 2; c.ny = (f.ny + 1) / 2; c.nz = (f.nz + 1) / 2;
                c.n = (long long)c.nx * c.ny * c.nz;
                CUDA_CHECK(cudaMalloc(&c.phi, sizeof(float) * c.n));
                CUDA_CHECK(cudaMalloc(&c.mask, c.n));
                CUDA_CHECK(cudaMalloc(&c.diag, sizeof(float) * c.n));
                CUDA_CHECK(cudaMalloc(&c.x, sizeof(float) * c.n));
                CUDA_CHECK(cudaMalloc(&c.b, sizeof(float) * c.n));
                c.nchunk = ngrid(c.n, TB);
                CUDA_CHECK(cudaMalloc(&c.flag, c.nchunk));
                lv_.push_back(c);
            }
        }

        int rx_ = 0, ry_ = 0, rz_ = 0, n_ = 0;
        float ds_ = 0.0f, inv_ds_ = 0.0f;
        long long cnt_[3] = {0, 0, 0};
        long long ncell_ = 0;
        int nblk_ = 0;

        float* d_mass_[3] = {nullptr, nullptr, nullptr};
        float* d_u_[3] = {nullptr, nullptr, nullptr};
        int sm_count_ = 1;
        SwDims sw_[3] = {};
        float* d_phi_ = nullptr;
        float* d_diag_ = nullptr;
        unsigned char* d_mask_ = nullptr;
        float *d_q_ = nullptr, *d_r_ = nullptr, *d_p_ = nullptr, *d_ap_ = nullptr, *d_z_ = nullptr,
              *d_b_ = nullptr, *d_part_ = nullptr, *d_part2_ = nullptr, *d_scalar_ = nullptr;
        float *d_nb2_ = nullptr, *d_rz_ = nullptr, *d_rz2_ = nullptr, *d_pap_ = nullptr,
              *d_rr_ = nullptr, *d_alpha_ = nullptr, *d_beta_ = nullptr;
        TileDims td_ = {0, 0, 0};
        int num_tiles_ = 0;
        size_t cub_bytes_ = 0;
        unsigned int *d_counts_ = nullptr, *d_starts_ = nullptr, *d_cursor_ = nullptr;
        void* d_cub_ = nullptr;
        float4* d_spos_ = nullptr;
        std::vector<Level> lv_;
    };

} // namespace ref_impl

PYBIND11_MODULE(apic_ref, m)
{
    m.doc() = "pybind11 + CUDA: one APIC step on a MAC grid";

    py::class_<ref_impl::Apic>(m, "Apic")
        .def(py::init<>())
        .def("input", &ref_impl::Apic::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_c"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("gravity"), py::arg("tol"),
             "Input the particle positions par_p, velocities par_u and affine "
             "matrices par_c, the cell resolution, len_y (ds = len_y / res_y),"
             " dt, gravity and the pressure tolerance tol, copy the arrays to "
             "the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::Apic::exec,
             "Run one APIC step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::Apic::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_c"),
             "Output the advected positions, the updated velocities and the "
             "updated affine matrices back into numpy arrays.");
}
