#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <algorithm>
#include <utility>
#include <vector>

namespace py = pybind11;

// Reference solver. Stage 1 is one fused RK2 semi-Lagrangian kernel. Stages 2 and 3 are
// preconditioned conjugate gradients, each preconditioned by one geometric multigrid V-cycle
// with red-black Gauss-Seidel smoothing: the three viscosity systems on their unknown grids,
// the pressure system on the cells. A system is described by its three MAC-shaped face-weight
// arrays; the coarse levels average the fine weights. Every row is classified once per call
// as plain (interior, all six weights one), dead (all six weights zero) or mixed, so the common
// rows skip the weight reads.

constexpr int TB = 512;                  // threads of the 1-D kernels
constexpr int BX = 32, BY = 4, BZ = 2;   // advection block
constexpr int SBX = 32, SBY = 8, SBZ = 2;  // coarse-level smoother block
constexpr int TS = 8;                    // edge of the level-0 smoother's shared-memory tile
constexpr int SUMB = 256;                // blocks of the first stage of a reduction
constexpr int MIN_COARSE = 8;            // coarsest level: no edge below this
constexpr int BOTTOM_SWEEPS = 16;        // red-black sweeps on the coarsest level
constexpr int V_L0 = 3, V_DEEP = 2;      // viscosity smoothing sweeps: level 0, deeper levels
constexpr int P_L0 = 2, P_DEEP = 2;      // pressure smoothing sweeps: level 0, deeper levels
constexpr int MAX_ITERS = 300;           // PCG safeguard
constexpr int MAX_RESTARTS = 4;
constexpr int OP_P = 3;                  // system index of the pressure (0..2: viscosity)

constexpr char ROW_MIXED = 0, ROW_PLAIN = 1, ROW_DEAD = 2;

static inline int ngrid(long long n, int tb) { return (int)((n + tb - 1) / tb); }

struct Dims { int nx, ny, nz; };

// One level's operator: its three face-weight arrays and the row classification.
struct W {
    const float* x;
    const float* y;
    const float* z;
    const char* p;
};

// (i, j, k) of the linear index t; 32-bit arithmetic, as no grid reaches 2^32 entries.
__device__ __forceinline__ void decode(long long t, int ny, int nz, int& i, int& j, int& k) {
    const unsigned u = (unsigned)t, v = u / (unsigned)nz;
    k = (int)(u - v * (unsigned)nz);
    i = (int)(v / (unsigned)ny);
    j = (int)(v - (unsigned)i * (unsigned)ny);
}

// ---------------------------------------------------------------------------------------------
// Stage 1: advection
// ---------------------------------------------------------------------------------------------

// Trilinear sample in the array's index space, clamped to [1e-4, dim-1-1e-4].
__device__ __forceinline__ float trilerp(const float* __restrict__ f, Dims d, float px, float py,
                                         float pz) {
    px = fminf(fmaxf(px, 1e-4f), (float)(d.nx - 1) - 1e-4f);
    py = fminf(fmaxf(py, 1e-4f), (float)(d.ny - 1) - 1e-4f);
    pz = fminf(fmaxf(pz, 1e-4f), (float)(d.nz - 1) - 1e-4f);
    const int i0 = (int)px, j0 = (int)py, k0 = (int)pz;
    const float tx = px - (float)i0, ty = py - (float)j0, tz = pz - (float)k0;
    const long long b = ((long long)i0 * d.ny + j0) * d.nz + k0;
    const long long si = (long long)d.ny * d.nz, sj = d.nz;
    const float c000 = f[b], c100 = f[b + si];
    const float c010 = f[b + sj], c110 = f[b + si + sj];
    const float c001 = f[b + 1], c101 = f[b + si + 1];
    const float c011 = f[b + sj + 1], c111 = f[b + si + sj + 1];
    const float c00 = c000 + tx * (c100 - c000), c10 = c010 + tx * (c110 - c010);
    const float c01 = c001 + tx * (c101 - c001), c11 = c011 + tx * (c111 - c011);
    const float c0 = c00 + ty * (c10 - c00), c1 = c01 + ty * (c11 - c01);
    return c0 + tz * (c1 - c0);
}

struct Vel {
    const float* x;
    const float* y;
    const float* z;
    Dims dx, dy, dz;
};

__device__ __forceinline__ void sample_velocity(const Vel& v, float gx, float gy, float gz,
                                                float& ox, float& oy, float& oz) {
    ox = trilerp(v.x, v.dx, gx, gy - 0.5f, gz - 0.5f);
    oy = trilerp(v.y, v.dy, gx - 0.5f, gy, gz - 0.5f);
    oz = trilerp(v.z, v.dz, gx - 0.5f, gy - 0.5f, gz);
}

// Advects the sample (i, j, k) of the field q (offset ox, oy, oz) and writes it, or the zero of
// the no-flux condition where the face's pressure weight is zero.
__device__ __forceinline__ void advect_one(const Vel& v, const float* __restrict__ q, Dims dq,
                                           const float* __restrict__ wc, float* __restrict__ out,
                                           int i, int j, int k, float ox, float oy, float oz,
                                           float h) {
    if (i >= dq.nx || j >= dq.ny || k >= dq.nz) return;
    const long long t = ((long long)i * dq.ny + j) * dq.nz + k;
    if (wc[t] == 0.0f) { out[t] = 0.0f; return; }
    const float gx = (float)i + ox, gy = (float)j + oy, gz = (float)k + oz;
    float k1x, k1y, k1z, k2x, k2y, k2z;
    sample_velocity(v, gx, gy, gz, k1x, k1y, k1z);
    sample_velocity(v, gx - 0.5f * h * k1x, gy - 0.5f * h * k1y, gz - 0.5f * h * k1z, k2x, k2y,
                    k2z);
    out[t] = trilerp(q, dq, gx - h * k2x - ox, gy - h * k2y - oy, gz - h * k2z - oz);
}

__global__ __launch_bounds__(BX* BY* BZ) void k_advect(Vel v, const float* __restrict__ cx,
                                                       const float* __restrict__ cy,
                                                       const float* __restrict__ cz,
                                                       float* __restrict__ ax,
                                                       float* __restrict__ ay,
                                                       float* __restrict__ az, float h) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    advect_one(v, v.x, v.dx, cx, ax, i, j, k, 0.f, .5f, .5f, h);
    advect_one(v, v.y, v.dy, cy, ay, i, j, k, .5f, 0.f, .5f, h);
    advect_one(v, v.z, v.dz, cz, az, i, j, k, .5f, .5f, 0.f, h);
}

// ---------------------------------------------------------------------------------------------
// The operators. Row t of a system on an (nx, ny, nz) grid with face weights w:
//   viscosity (op 0..2):  (base + a * sum(2 - w)) x_t - a * sum over unknown neighbours w x_n
//   pressure  (op 3):     a * sum(w) x_t          - a * sum over neighbours w x_n
// base is one on the finest level; a is alpha there (one for the pressure).
// ---------------------------------------------------------------------------------------------

__device__ __forceinline__ void row_parts(W w, const float* __restrict__ x, long long t, int i,
                                          int j, int k, int nx, int ny, int nz, float& sw,
                                          float& sx) {
    const long long st = (long long)ny * nz;
    const char kind = w.p[t];
    if (kind == ROW_DEAD) { sw = 0.0f; sx = 0.0f; return; }
    if (kind == ROW_PLAIN) {
        sw = 6.0f;
        sx = x[t - st] + x[t + st] + x[t - nz] + x[t + nz] + x[t - 1] + x[t + 1];
        return;
    }
    const long long fx = t;
    const long long fy = ((long long)i * (ny + 1) + j) * nz + k;
    const long long fz = ((long long)i * ny + j) * (nz + 1) + k;
    float v;
    sw = 0.0f; sx = 0.0f;
    v = w.x[fx];      sw += v; if (i > 0) sx += v * x[t - st];
    v = w.x[fx + st]; sw += v; if (i < nx - 1) sx += v * x[t + st];
    v = w.y[fy];      sw += v; if (j > 0) sx += v * x[t - nz];
    v = w.y[fy + nz]; sw += v; if (j < ny - 1) sx += v * x[t + nz];
    v = w.z[fz];      sw += v; if (k > 0) sx += v * x[t - 1];
    v = w.z[fz + 1];  sw += v; if (k < nz - 1) sx += v * x[t + 1];
}

__device__ __forceinline__ float row_diag(float sw, int op, float base, float a) {
    return (op == OP_P) ? a * sw : base + a * (12.0f - sw);
}

__device__ __forceinline__ float apply_row(W w, const float* __restrict__ x, long long t, int i,
                                           int j, int k, int nx, int ny, int nz, int op,
                                           float base, float a) {
    float sw, sx;
    row_parts(w, x, t, i, j, k, nx, ny, nz, sw, sx);
    return row_diag(sw, op, base, a) * x[t] - a * sx;
}

// Classifies every row; with part given, also sums the rows that are not dead, per block.
__global__ void k_build_kind(W w, char* __restrict__ kind, int nx, int ny, int nz,
                             float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float live = 0.0f;
    if (t < (long long)nx * ny * nz) {
        int i, j, k; decode(t, ny, nz, i, j, k);
        const long long st = (long long)ny * nz;
        const long long fy = ((long long)i * (ny + 1) + j) * nz + k;
        const long long fz = ((long long)i * ny + j) * (nz + 1) + k;
        const float a = w.x[t], b = w.x[t + st], c = w.y[fy];
        const float e = w.y[fy + nz], f = w.z[fz], g = w.z[fz + 1];
        const bool inside = i > 0 && i < nx - 1 && j > 0 && j < ny - 1 && k > 0 && k < nz - 1;
        char kd;
        if (inside && a == 1.0f && b == 1.0f && c == 1.0f && e == 1.0f && f == 1.0f && g == 1.0f)
            kd = ROW_PLAIN;
        else if (a == 0.0f && b == 0.0f && c == 0.0f && e == 0.0f && f == 0.0f && g == 0.0f)
            kd = ROW_DEAD;
        else
            kd = ROW_MIXED;
        kind[t] = kd;
        live = (kd != ROW_DEAD) ? 1.0f : 0.0f;
    }
    if (part != nullptr) {
        const float r = BR(tmp).Sum(live);
        if (threadIdx.x == 0) part[blockIdx.x] = r;
    }
}

// A coarse level's weights: the mean of the fine faces the coarse face covers.
__global__ void k_coarsen_w(const float* __restrict__ fw, float* __restrict__ cw, int fa,
                            int fb, int fc, int ca, int cb, int cc, int axis) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)ca * cb * cc) return;
    int i, j, k; decode(t, cb, cc, i, j, k);
    const int i0 = (axis == 0) ? min(2 * i, fa - 1) : 2 * i;
    const int j0 = (axis == 1) ? min(2 * j, fb - 1) : 2 * j;
    const int k0 = (axis == 2) ? min(2 * k, fc - 1) : 2 * k;
    float s = 0.0f;
    int n = 0;
    for (int u = 0; u < ((axis == 0) ? 1 : 2); ++u) {
        const int fi = i0 + u;
        if (fi >= fa) continue;
        for (int v = 0; v < ((axis == 1) ? 1 : 2); ++v) {
            const int fj = j0 + v;
            if (fj >= fb) continue;
            for (int q = 0; q < ((axis == 2) ? 1 : 2); ++q) {
                const int fk = k0 + q;
                if (fk >= fc) continue;
                s += fw[((long long)fi * fb + fj) * fc + fk];
                ++n;
            }
        }
    }
    cw[t] = (n > 0) ? s / (float)n : 0.0f;
}

// y = A p and the per-block partial sums of p . A p.
__global__ void k_matvec_dot(W w, const float* __restrict__ x, float* __restrict__ y, int nx,
                             int ny, int nz, int op, float base, float a,
                             float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float d = 0.0f;
    if (t < (long long)nx * ny * nz) {
        int i, j, k; decode(t, ny, nz, i, j, k);
        const float v = apply_row(w, x, t, i, j, k, nx, ny, nz, op, base, a);
        y[t] = v;
        d = v * x[t];
    }
    const float r = BR(tmp).Sum(d);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

// r = b - A x and the per-block partial sums of r . r.
__global__ void k_residual(W w, const float* __restrict__ x, const float* __restrict__ b,
                           float* __restrict__ r, int nx, int ny, int nz, int op, float base,
                           float a, float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float d = 0.0f;
    if (t < (long long)nx * ny * nz) {
        int i, j, k; decode(t, ny, nz, i, j, k);
        const float v = b[t] - apply_row(w, x, t, i, j, k, nx, ny, nz, op, base, a);
        r[t] = v;
        d = v * v;
    }
    const float s = BR(tmp).Sum(d);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// Level-0 smoother: `sweeps` red-black Gauss-Seidel sweeps on an 8^3 tile held in shared
// memory, the first colour first_color, reading x and writing xout (which may be x). The
// tile's halo is read once, so across tile boundaries the sweep is block-Jacobi. With cx
// given, x is first corrected by the piecewise-constant prolongation of the coarse level's
// cx; then xout must not be x. With x_zero, x is taken to be zero and not read. With part
// given, also sums xout . b per block.
__global__ __launch_bounds__(TS* TS* TS, 3) void k_smooth_tiled(W w, float* __restrict__ x,
                                                             const float* __restrict__ b,
                                                             int nx, int ny, int nz, int op,
                                                             float base, float a, int sweeps,
                                                             int first_color,
                                                             const float* __restrict__ cx,
                                                             int cny, int cnz,
                                                             float* __restrict__ xout,
                                                             int x_zero,
                                                             float* __restrict__ part) {
    __shared__ float xs[TS + 2][TS + 2][TS + 2];
    __shared__ float bs[TS][TS][TS];
    __shared__ float swx[TS + 1][TS][TS];
    __shared__ float swy[TS][TS + 1][TS];
    __shared__ float swz[TS][TS][TS + 1];
    __shared__ char ks[TS][TS][TS];
    __shared__ int tile_plain;

    const int bi = blockIdx.z * TS, bj = blockIdx.y * TS, bk = blockIdx.x * TS;
    const int li = threadIdx.z, lj = threadIdx.y, lk = threadIdx.x;
    const int i = bi + li, j = bj + lj, k = bk + lk;
    const int tid = (li * TS + lj) * TS + lk;

    for (int t = tid; t < (TS + 2) * (TS + 2) * (TS + 2); t += TS * TS * TS) {
        const int p = t / ((TS + 2) * (TS + 2));
        const int q = (t / (TS + 2)) % (TS + 2);
        const int r = t % (TS + 2);
        const int gi = bi + p - 1, gj = bj + q - 1, gk = bk + r - 1;
        const bool in = gi >= 0 && gi < nx && gj >= 0 && gj < ny && gk >= 0 && gk < nz;
        float v = 0.0f;
        if (in && !x_zero) {
            v = x[((long long)gi * ny + gj) * nz + gk];
            if (cx != nullptr)  // add the prolonged coarse correction first
                v += cx[((long long)(gi >> 1) * cny + (gj >> 1)) * cnz + (gk >> 1)];
        }
        xs[p][q][r] = v;
    }

    const bool live = (i < nx && j < ny && k < nz);
    if (tid == 0) tile_plain = 1;
    if (live) {
        const long long t0 = ((long long)i * ny + j) * nz + k;
        bs[li][lj][lk] = b[t0];
        ks[li][lj][lk] = w.p[t0];
    } else {
        ks[li][lj][lk] = ROW_DEAD;
    }
    __syncthreads();
    if (ks[li][lj][lk] != ROW_PLAIN) tile_plain = 0;
    __syncthreads();

    if (!tile_plain) {
        for (int t = tid; t < (TS + 1) * TS * TS; t += TS * TS * TS) {
            const int p = t / (TS * TS), q = (t / TS) % TS, r = t % TS;
            const int gi = bi + p, gj = bj + q, gk = bk + r;
            swx[p][q][r] = (gi <= nx && gj < ny && gk < nz)
                               ? w.x[((long long)gi * ny + gj) * nz + gk] : 0.0f;
            const int hi = bi + q, hj = bj + p, hk = bk + r;
            swy[q][p][r] = (hi < nx && hj <= ny && hk < nz)
                               ? w.y[((long long)hi * (ny + 1) + hj) * nz + hk] : 0.0f;
            const int qi = bi + q, qj = bj + r, qk = bk + p;
            swz[q][r][p] = (qi < nx && qj < ny && qk <= nz)
                               ? w.z[((long long)qi * ny + qj) * (nz + 1) + qk] : 0.0f;
        }
    }
    __syncthreads();

    for (int s = 0; s < sweeps; ++s)
        for (int c = 0; c < 2; ++c) {
            if (live && (((i + j + k) & 1) == (first_color ^ c))) {
                const char kd = ks[li][lj][lk];
                float sw, sx;
                if (kd == ROW_PLAIN) {
                    sw = 6.0f;
                    sx = xs[li][lj + 1][lk + 1] + xs[li + 2][lj + 1][lk + 1] +
                         xs[li + 1][lj][lk + 1] + xs[li + 1][lj + 2][lk + 1] +
                         xs[li + 1][lj + 1][lk] + xs[li + 1][lj + 1][lk + 2];
                } else if (kd == ROW_DEAD) {
                    sw = 0.0f; sx = 0.0f;
                } else {
                    const float wxm = swx[li][lj][lk], wxp = swx[li + 1][lj][lk];
                    const float wym = swy[li][lj][lk], wyp = swy[li][lj + 1][lk];
                    const float wzm = swz[li][lj][lk], wzp = swz[li][lj][lk + 1];
                    sw = 0.0f; sx = 0.0f;
                    sw += wxm; if (i > 0) sx += wxm * xs[li][lj + 1][lk + 1];
                    sw += wxp; if (i < nx - 1) sx += wxp * xs[li + 2][lj + 1][lk + 1];
                    sw += wym; if (j > 0) sx += wym * xs[li + 1][lj][lk + 1];
                    sw += wyp; if (j < ny - 1) sx += wyp * xs[li + 1][lj + 2][lk + 1];
                    sw += wzm; if (k > 0) sx += wzm * xs[li + 1][lj + 1][lk];
                    sw += wzp; if (k < nz - 1) sx += wzp * xs[li + 1][lj + 1][lk + 2];
                }
                const float d = row_diag(sw, op, base, a);
                xs[li + 1][lj + 1][lk + 1] =
                    (d > 0.0f) ? (bs[li][lj][lk] + a * sx) * __frcp_rn(d) : 0.0f;
            }
            __syncthreads();
        }

    const float zv = xs[li + 1][lj + 1][lk + 1];
    if (live) xout[((long long)i * ny + j) * nz + k] = zv;

    if (part != nullptr) {
        typedef cub::BlockReduce<float, TS, cub::BLOCK_REDUCE_WARP_REDUCTIONS, TS, TS> BR;
        __shared__ typename BR::TempStorage tmp;
        const float r = BR(tmp).Sum(live ? zv * bs[li][lj][lk] : 0.0f);
        if (tid == 0)
            part[blockIdx.x + gridDim.x * (blockIdx.y + (long long)gridDim.y * blockIdx.z)] = r;
    }
}

// Coarse-level smoother: one colour of a red-black Gauss-Seidel sweep, in global memory.
__global__ __launch_bounds__(SBX* SBY* SBZ) void k_smooth(W w, float* __restrict__ x,
                                                          const float* __restrict__ b, int nx,
                                                          int ny, int nz, int op, float base,
                                                          float a, int color) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    if (((i + j + k) & 1) != color) return;
    const long long t = ((long long)i * ny + j) * nz + k;
    float sw, sx;
    row_parts(w, x, t, i, j, k, nx, ny, nz, sw, sx);
    const float d = row_diag(sw, op, base, a);
    x[t] = (d > 0.0f) ? (b[t] + a * sx) * __frcp_rn(d) : 0.0f;
}

// Coarsest level: red-black sweeps by a single block.
__global__ __launch_bounds__(512) void k_bottom(W w, float* __restrict__ x,
                                                const float* __restrict__ b, int nx, int ny,
                                                int nz, int op, float base, float a,
                                                int sweeps) {
    const long long tot = (long long)nx * ny * nz;
    for (int s = 0; s < sweeps; ++s) {
        for (int color = 0; color < 2; ++color) {
            for (long long t = threadIdx.x; t < tot; t += blockDim.x) {
                int i, j, k; decode(t, ny, nz, i, j, k);
                if (((i + j + k) & 1) != color) continue;
                float sw, sx;
                row_parts(w, x, t, i, j, k, nx, ny, nz, sw, sx);
                const float d = row_diag(sw, op, base, a);
                x[t] = (d > 0.0f) ? (b[t] + a * sx) * __frcp_rn(d) : 0.0f;
            }
            __syncthreads();
        }
    }
}

// Restricts the residual b - A x by summing each 2x2x2 block (scaled), and zeroes the coarse
// iterate.
__global__ void k_restrict(W w, const float* __restrict__ x, const float* __restrict__ b,
                           float* __restrict__ cb, float* __restrict__ cx, int nx, int ny,
                           int nz, int cnx, int cny, int cnz, int op, float base, float a,
                           float rscale) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)cnx * cny * cnz) return;
    int ci, cj, ck; decode(t, cny, cnz, ci, cj, ck);
    float s = 0.0f;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int i = 2 * ci + u;
        if (i >= nx) continue;
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int j = 2 * cj + v;
            if (j >= ny) continue;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int k = 2 * ck + q;
                if (k >= nz) continue;
                const long long f = ((long long)i * ny + j) * nz + k;
                s += b[f] - apply_row(w, x, f, i, j, k, nx, ny, nz, op, base, a);
            }
        }
    }
    cb[t] = rscale * s;
    cx[t] = 0.0f;
}

// Piecewise-constant prolongation of the coarse correction.
__global__ void k_prolong(float* __restrict__ x, const float* __restrict__ cx, int nx, int ny,
                          int nz, int cny, int cnz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)nx * ny * nz) return;
    int i, j, k; decode(t, ny, nz, i, j, k);
    x[t] += cx[(((long long)(i >> 1)) * cny + (j >> 1)) * cnz + (k >> 1)];
}

// ---------------------------------------------------------------------------------------------
// Stage 3: divergence and correction
// ---------------------------------------------------------------------------------------------

// b = -D, the negated weighted divergence of every cell.
__global__ void k_div(const float* __restrict__ ux, const float* __restrict__ uy,
                      const float* __restrict__ uz, W w, float* __restrict__ b, int rx, int ry,
                      int rz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)rx * ry * rz) return;
    int i, j, k; decode(t, ry, rz, i, j, k);
    const long long ix = t;
    const long long iy = ((long long)i * (ry + 1) + j) * rz + k;
    const long long iz = ((long long)i * ry + j) * (rz + 1) + k;
    const long long st = (long long)ry * rz;
    b[t] = -((w.x[ix + st] * ux[ix + st] - w.x[ix] * ux[ix]) +
             (w.y[iy + rz] * uy[iy + rz] - w.y[iy] * uy[iy]) +
             (w.z[iz + 1] * uz[iz + 1] - w.z[iz] * uz[iz]));
}

// u -= grad q across every open interior face (the low face of each cell).
__global__ void k_correct(float* __restrict__ ux, float* __restrict__ uy,
                          float* __restrict__ uz, W w, const float* __restrict__ q, int rx,
                          int ry, int rz) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)rx * ry * rz) return;
    int i, j, k; decode(t, ry, rz, i, j, k);
    const float qc = q[t];
    long long f;
    if (i > 0) {
        f = t;
        if (w.x[f] > 0.0f) ux[f] -= qc - q[t - (long long)ry * rz];
    }
    if (j > 0) {
        f = ((long long)i * (ry + 1) + j) * rz + k;
        if (w.y[f] > 0.0f) uy[f] -= qc - q[t - rz];
    }
    if (k > 0) {
        f = ((long long)i * ry + j) * (rz + 1) + k;
        if (w.z[f] > 0.0f) uz[f] -= qc - q[t - 1];
    }
}

// ---------------------------------------------------------------------------------------------
// Stage 2: moving a component between its field and its unknown grid
// ---------------------------------------------------------------------------------------------

// b = r = the component's unknowns (the field less its two wall-normal planes), and the
// per-block partial sums of b . b.
__global__ void k_pack(const float* __restrict__ f, float* __restrict__ b, float* __restrict__ r,
                       int nx, int ny, int nz, int fny, int fnz, int comp,
                       float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (t < (long long)nx * ny * nz) {
        int i, j, k; decode(t, ny, nz, i, j, k);
        v = f[((long long)(i + (comp == 0)) * fny + (j + (comp == 1))) * fnz + (k + (comp == 2))];
        b[t] = v;
        r[t] = v;
    }
    const float s = BR(tmp).Sum(v * v);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// Writes the solution back into the field, with the no-flux zeros: the two wall-normal planes
// and every face whose pressure weight is zero.
__global__ void k_unpack(const float* __restrict__ x, const float* __restrict__ wc,
                         float* __restrict__ f, int nx, int ny, int nz, int fnx, int fny,
                         int fnz, int comp) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)fnx * fny * fnz) return;
    int fi, fj, fk; decode(t, fny, fnz, fi, fj, fk);
    const int i = fi - (comp == 0), j = fj - (comp == 1), k = fk - (comp == 2);
    f[t] = (i >= 0 && i < nx && j >= 0 && j < ny && k >= 0 && k < nz && wc[t] != 0.0f)
               ? x[((long long)i * ny + j) * nz + k]
               : 0.0f;
}

// ---------------------------------------------------------------------------------------------
// Vector kernels and reductions (scalars stay on the device)
// ---------------------------------------------------------------------------------------------

__global__ void k_dot_partial(const float* __restrict__ a, const float* __restrict__ b,
                              float* __restrict__ part, long long n) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const float s = (i < n) ? a[i] * b[i] : 0.0f;
    const float r = BR(tmp).Sum(s);
    if (threadIdx.x == 0) part[blockIdx.x] = r;
}

__global__ void k_sum_partial(const float* __restrict__ a, float* __restrict__ part,
                              long long n) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const float s = (i < n) ? a[i] : 0.0f;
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

// y -= mean over the live rows (sum / count), and r = y; per-block partial sums of y . y.
__global__ void k_recenter(W w, float* y, float* r,
                           const float* __restrict__ sum, const float* __restrict__ count,
                           long long n, float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    float v = 0.0f;
    if (t < n) {
        const float mean = *sum / fmaxf(*count, 1.0f);
        v = y[t];
        if (w.p[t] != ROW_DEAD) v -= mean;
        y[t] = v;
        r[t] = v;
    }
    const float s = BR(tmp).Sum(v * v);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// alpha = rz / pAp;  x += alpha p;  r -= alpha Ap;  per-block partial sums of r . r.
__global__ void k_cg_update(float* __restrict__ x, float* __restrict__ r,
                            const float* __restrict__ p, const float* __restrict__ ap,
                            const float* __restrict__ rz, const float* __restrict__ pap,
                            long long n, float* __restrict__ part) {
    typedef cub::BlockReduce<float, TB> BR;
    __shared__ typename BR::TempStorage tmp;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const float alpha = *rz / (*pap + 1e-30f);
    float v = 0.0f;
    if (i < n) {
        x[i] += alpha * p[i];
        v = r[i] - alpha * ap[i];
        r[i] = v;
    }
    const float s = BR(tmp).Sum(v * v);
    if (threadIdx.x == 0) part[blockIdx.x] = s;
}

// p = z + (rz_new / rz_old) p.
__global__ void k_cg_direction(float* __restrict__ p, const float* __restrict__ z,
                               const float* __restrict__ rz_new,
                               const float* __restrict__ rz_old, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const float beta = *rz_new / (*rz_old + 1e-30f);
    if (i < n) p[i] = z[i] + beta * p[i];
}

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // One full Stable Fluids step on a MAC grid: a semi-Lagrangian self-
    // advection with an RK2 backtrace, an implicit viscosity solve, and a
    // pressure projection, in that order, inside a closed box. The three
    // stages, the traces, the two linear systems -- both cut around a solid
    // obstacle, with a weight per coupling -- and how a wall enters each of them
    // are all specified in the task description; this block only pins the array
    // formats.
    //
    // --- input format ------------------------------------------------------
    // The three velocity fields are float32, C-contiguous, and staggered:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes; the three must agree on
    // it. Subtract a field's own offset from the grid-unit query point to get
    // its position in the array's index space, and interpolate there, both when
    // tracing and when sampling the component being advected.
    //
    // The offsets also say which of a component's walls is which in the
    // viscosity stage. A zero in an offset means that component's nodes sit *on*
    // the two walls perpendicular to that axis; a half means they sit half a
    // cell inside them.
    //
    // Twelve more float32 arrays come alongside, each holding the fraction of a
    // face open to fluid. Three are the pressure system's, on the MAC faces, and
    // share the shapes above. Nine are the viscosity systems', on the faces of
    // the dual box centred on a velocity node, MAC-shaped on that component's
    // unknown grid -- the field less the two planes it is normal to:
    //
    //   c_x, c_y, c_z     the shapes of u_x, u_y, u_z
    //   v_xx, v_xy, v_xz  (res_x, res_y, res_z) (res_x-1, res_y+1, res_z)
    //                     (res_x-1, res_y, res_z+1)
    //   v_yx, v_yy, v_yz  (res_x+1, res_y-1, res_z) (res_x, res_y, res_z)
    //                     (res_x, res_y-1, res_z+1)
    //   v_zx, v_zy, v_zz  (res_x+1, res_y, res_z-1) (res_x, res_y+1, res_z-1)
    //                     (res_x, res_y, res_z)
    //
    // They are fixed for the whole step: the solid does not move.
    //
    // The physical domain length len_y comes alongside, and the grid spacing
    // follows as ds = len_y / res_y, with x and z assumed to share it. A trace
    // runs in grid units, so a velocity displaces a point by dt times itself
    // over ds. nu is the kinematic viscosity, dt the timestep, and tol the
    // relative residual both the viscosity systems and the pressure system are
    // solved to.
    //
    // Nothing beyond these fifteen arrays and four scalars is part of the
    // interface. The field each stage hands the next, the iterates of the two
    // solves, the pressure and whatever a preconditioner wants are yours to
    // allocate, as is the choice of solver for each of the two -- they are
    // different operators and nothing requires the same one. The systems
    // themselves and the tolerance are not yours to choose.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays with the same staggered shapes as the inputs,
    // holding the field the step leaves. Nothing is written to disk: the caller
    // supplies the destination arrays and output() fills them.
    class StableFluids
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields and the twelve weight fields, keep the kinematic viscosity nu,
        // the timestep dt, the physical y-length len_y (ds = len_y/res_y) and
        // the tolerance tol, copy each array into a device buffer of the same
        // layout, allocate a device buffer for each output, then call
        // allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   py::array_t<float, py::array::c_style> c_x,
                   py::array_t<float, py::array::c_style> c_y,
                   py::array_t<float, py::array::c_style> c_z,
                   py::array_t<float, py::array::c_style> v_xx,
                   py::array_t<float, py::array::c_style> v_xy,
                   py::array_t<float, py::array::c_style> v_xz,
                   py::array_t<float, py::array::c_style> v_yx,
                   py::array_t<float, py::array::c_style> v_yy,
                   py::array_t<float, py::array::c_style> v_yz,
                   py::array_t<float, py::array::c_style> v_zx,
                   py::array_t<float, py::array::c_style> v_zy,
                   py::array_t<float, py::array::c_style> v_zz,
                   float nu,
                   float dt,
                   float len_y,
                   float tol)
        {
            auto bx = u_x.request();
            if (bx.ndim != 3 || bx.shape[0] < 3 || bx.shape[1] < 2 || bx.shape[2] < 2)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z) "
                                         "with every resolution greater than one");
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            nu_ = nu;
            dt_ = dt;
            len_y_ = len_y;
            tol_ = tol;

            const int rx = res_x_, ry = res_y_, rz = res_z_;
            // Checks one array's shape.
            auto check = [](py::array_t<float, py::array::c_style> &a,
                            int d0, int d1, int d2, const char *name, const char *shape)
            {
                if (a.ndim() != 3 || a.shape(0) != d0 || a.shape(1) != d1 || a.shape(2) != d2)
                    throw std::runtime_error(std::string(name) + " must have shape " + shape);
            };
            check(u_y, rx, ry + 1, rz, "u_y", "(res_x, res_y+1, res_z)");
            check(u_z, rx, ry, rz + 1, "u_z", "(res_x, res_y, res_z+1)");
            check(c_x, rx + 1, ry, rz, "c_x", "(res_x+1, res_y, res_z)");
            check(c_y, rx, ry + 1, rz, "c_y", "(res_x, res_y+1, res_z)");
            check(c_z, rx, ry, rz + 1, "c_z", "(res_x, res_y, res_z+1)");
            check(v_xx, rx, ry, rz, "v_xx", "(res_x, res_y, res_z)");
            check(v_xy, rx - 1, ry + 1, rz, "v_xy", "(res_x-1, res_y+1, res_z)");
            check(v_xz, rx - 1, ry, rz + 1, "v_xz", "(res_x-1, res_y, res_z+1)");
            check(v_yx, rx + 1, ry - 1, rz, "v_yx", "(res_x+1, res_y-1, res_z)");
            check(v_yy, rx, ry, rz, "v_yy", "(res_x, res_y, res_z)");
            check(v_yz, rx, ry - 1, rz + 1, "v_yz", "(res_x, res_y-1, res_z+1)");
            check(v_zx, rx + 1, ry, rz - 1, "v_zx", "(res_x+1, res_y, res_z-1)");
            check(v_zy, rx, ry + 1, rz - 1, "v_zy", "(res_x, res_y+1, res_z-1)");
            check(v_zz, rx, ry, rz, "v_zz", "(res_x, res_y, res_z)");

            // Allocates an array's device buffer and copies it there.
            auto upload = [](py::array_t<float, py::array::c_style> &a, float **dst,
                             const char *name)
            {
                const size_t bytes = sizeof(float) * a.size();
                ck(cudaMalloc(dst, bytes), (std::string("cudaMalloc ") + name).c_str());
                ck(cudaMemcpy(*dst, a.data(), bytes, cudaMemcpyHostToDevice),
                   (std::string("H2D ") + name).c_str());
            };
            upload(u_x, &d_u_x_, "u_x");
            upload(u_y, &d_u_y_, "u_y");
            upload(u_z, &d_u_z_, "u_z");
            upload(c_x, &d_c_x_, "c_x");
            upload(c_y, &d_c_y_, "c_y");
            upload(c_z, &d_c_z_, "c_z");
            upload(v_xx, &d_v_xx_, "v_xx");
            upload(v_xy, &d_v_xy_, "v_xy");
            upload(v_xz, &d_v_xz_, "v_xz");
            upload(v_yx, &d_v_yx_, "v_yx");
            upload(v_yy, &d_v_yy_, "v_yy");
            upload(v_yz, &d_v_yz_, "v_yz");
            upload(v_zx, &d_v_zx_, "v_zx");
            upload(v_zy, &d_v_zy_, "v_zy");
            upload(v_zz, &d_v_zz_, "v_zz");

            ck(cudaMalloc(&d_o_x_, sizeof(float) * (rx + 1) * ry * rz), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, sizeof(float) * rx * (ry + 1) * rz), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, sizeof(float) * rx * ry * (rz + 1)), "cudaMalloc o_z");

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

        ~StableFluids()
        {
            release();
            for (float *p : {d_u_x_, d_u_y_, d_u_z_, d_c_x_, d_c_y_, d_c_z_,
                             d_v_xx_, d_v_xy_, d_v_xz_, d_v_yx_, d_v_yy_, d_v_yz_,
                             d_v_zx_, d_v_zy_, d_v_zz_, d_o_x_, d_o_y_, d_o_z_})
                cudaFree(p);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float nu_ = 0.0f, dt_ = 0.0f, len_y_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, each laid out exactly as the array of the same
        // name: float32, row-major, in the shapes listed above. compute() may
        // overwrite them.
        //   velocity:         d_u_x_, d_u_y_, d_u_z_
        //   pressure weights: d_c_x_, d_c_y_, d_c_z_ (the shapes of u_x, u_y, u_z)
        //   viscosity weights of u_x, u_y and u_z: d_v_xx_ .. d_v_zz_
        float *d_u_x_ = nullptr, *d_u_y_ = nullptr, *d_u_z_ = nullptr;
        float *d_c_x_ = nullptr, *d_c_y_ = nullptr, *d_c_z_ = nullptr;
        float *d_v_xx_ = nullptr, *d_v_xy_ = nullptr, *d_v_xz_ = nullptr;
        float *d_v_yx_ = nullptr, *d_v_yy_ = nullptr, *d_v_yz_ = nullptr;
        float *d_v_zx_ = nullptr, *d_v_zy_ = nullptr, *d_v_zz_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, the same shapes as u_x, u_y and u_z. compute() writes the
        // result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            const int rx = res_x_, ry = res_y_, rz = res_z_;
            const float ds = len_y_ / (float)ry;
            alpha_ = nu_ * dt_ / (ds * ds);
            h_ = dt_ / ds;

            in_[0] = d_u_x_; in_[1] = d_u_y_; in_[2] = d_u_z_;
            out_[0] = d_o_x_; out_[1] = d_o_y_; out_[2] = d_o_z_;
            wc_[0] = d_c_x_; wc_[1] = d_c_y_; wc_[2] = d_c_z_;
            wv_[0][0] = d_v_xx_; wv_[0][1] = d_v_xy_; wv_[0][2] = d_v_xz_;
            wv_[1][0] = d_v_yx_; wv_[1][1] = d_v_yy_; wv_[1][2] = d_v_yz_;
            wv_[2][0] = d_v_zx_; wv_[2][1] = d_v_zy_; wv_[2][2] = d_v_zz_;

            fdim_[0] = {rx + 1, ry, rz};
            fdim_[1] = {rx, ry + 1, rz};
            fdim_[2] = {rx, ry, rz + 1};
            udim_[0] = {rx - 1, ry, rz};
            udim_[1] = {rx, ry - 1, rz};
            udim_[2] = {rx, ry, rz - 1};
            cdim_ = {rx, ry, rz};
            ncell_ = (long long)rx * ry * rz;
            long long nmax = ncell_;
            for (int f = 0; f < 3; ++f) {
                fcnt_[f] = (long long)fdim_[f].nx * fdim_[f].ny * fdim_[f].nz;
                ucnt_[f] = (long long)udim_[f].nx * udim_[f].ny * udim_[f].nz;
                nmax = std::max(nmax, ucnt_[f]);
            }

            ck(cudaMalloc(&d_b_, sizeof(float) * nmax), "cudaMalloc b");
            ck(cudaMalloc(&d_q_, sizeof(float) * nmax), "cudaMalloc q");
            ck(cudaMalloc(&d_r_, sizeof(float) * nmax), "cudaMalloc r");
            ck(cudaMalloc(&d_p_, sizeof(float) * nmax), "cudaMalloc p");
            ck(cudaMalloc(&d_ap_, sizeof(float) * nmax), "cudaMalloc ap");
            ck(cudaMalloc(&d_z_, sizeof(float) * nmax), "cudaMalloc z");
            ck(cudaMalloc(&d_zs_, sizeof(float) * nmax), "cudaMalloc z");
            pool_ = nmax / 4 + 64;
            ck(cudaMalloc(&d_poolx_, sizeof(float) * pool_), "cudaMalloc pool");
            ck(cudaMalloc(&d_poolb_, sizeof(float) * pool_), "cudaMalloc pool");
            int ntile = ngrid(rx, TS) * ngrid(ry, TS) * ngrid(rz, TS);
            for (int c = 0; c < 3; ++c)
                ntile = std::max(ntile, ngrid(udim_[c].nx, TS) * ngrid(udim_[c].ny, TS) *
                                            ngrid(udim_[c].nz, TS));
            ck(cudaMalloc(&d_part_, sizeof(float) * std::max(ngrid(nmax, TB), ntile)),
               "cudaMalloc part");
            ck(cudaMalloc(&d_part2_, sizeof(float) * SUMB), "cudaMalloc part2");
            ck(cudaMalloc(&d_scalar_, sizeof(float) * 8), "cudaMalloc scalars");
            d_nb2_ = d_scalar_; d_rz_ = d_scalar_ + 1; d_rz2_ = d_scalar_ + 2;
            d_pap_ = d_scalar_ + 3; d_rr_ = d_scalar_ + 4; d_sum_ = d_scalar_ + 5;
            d_count_ = d_scalar_ + 6;

            // Level 0 of each hierarchy reads the input weight buffers in place; the coarse
            // levels' weights are only allocated here, and filled by compute().
            for (int c = 0; c < 3; ++c) AllocHierarchy(c, udim_[c], alpha_, true, wv_[c]);
            AllocHierarchy(OP_P, cdim_, 1.0f, false, wc_);
        }

        void compute()
        {
            for (int sys = 0; sys < 4; ++sys) FillHierarchy(sys);
            Reduce(d_count_, hier_[OP_P][0].nblk);  // the live cells, from FillHierarchy(OP_P)

            // stage 1, with the no-flux zeros
            const Vel v = {in_[0], in_[1], in_[2], fdim_[0], fdim_[1], fdim_[2]};
            const dim3 blk(BX, BY, BZ);
            const dim3 grd((res_z_ + 1 + BX - 1) / BX, (res_y_ + 1 + BY - 1) / BY,
                           (res_x_ + 1 + BZ - 1) / BZ);
            k_advect<<<grd, blk>>>(v, wc_[0], wc_[1], wc_[2], out_[0], out_[1], out_[2], h_);

            // stage 2, each component written back with the no-flux zeros
            for (int c = 0; c < 3; ++c) Viscosity(c);

            // stage 3
            Project();
        }

        void release()
        {
            for (float* p : {d_b_, d_q_, d_r_, d_p_, d_ap_, d_z_, d_zs_, d_poolx_, d_poolb_,
                             d_part_,
                             d_part2_, d_scalar_})
                cudaFree(p);
            d_b_ = d_q_ = d_r_ = d_p_ = d_ap_ = d_z_ = d_zs_ = d_poolx_ = d_poolb_ = nullptr;
            d_part_ = d_part2_ = d_scalar_ = nullptr;
            for (int sys = 0; sys < 4; ++sys) {
                for (size_t l = 0; l < hier_[sys].size(); ++l) {
                    cudaFree(hier_[sys][l].p);
                    if (l == 0) continue;  // level 0's weights are the input buffers
                    for (int f = 0; f < 3; ++f) cudaFree(hier_[sys][l].w[f]);
                }
                hier_[sys].clear();
            }
        }

        // One level of a multigrid hierarchy.
        struct Level {
            int nx = 0, ny = 0, nz = 0;
            long long n = 0;
            float a = 0.0f;       // the level's coupling coefficient
            float* x = nullptr;   // iterate and right-hand side (level 0: set per V-cycle)
            float* b = nullptr;
            float* w[3] = {nullptr, nullptr, nullptr};
            char* p = nullptr;    // row classification
            long long wn[3] = {0, 0, 0};
            int nblk = 0;
        };

        void Viscosity(int comp)
        {
            const Dims u = udim_[comp];
            const long long n = ucnt_[comp];
            k_pack<<<ngrid(n, TB), TB>>>(out_[comp], d_b_, d_r_, u.nx, u.ny, u.nz,
                                         fdim_[comp].ny, fdim_[comp].nz, comp, d_part_);
            Reduce(d_nb2_, ngrid(n, TB));
            Solve(comp, 1.0f, alpha_, n, u, false);
            k_unpack<<<ngrid(fcnt_[comp], TB), TB>>>(d_q_, wc_[comp], out_[comp], u.nx, u.ny,
                                                     u.nz, fdim_[comp].nx, fdim_[comp].ny,
                                                     fdim_[comp].nz, comp);
        }

        void Project()
        {
            const W wp = weights(hier_[OP_P][0]);
            const int G = ngrid(ncell_, TB);
            k_div<<<G, TB>>>(out_[0], out_[1], out_[2], wp, d_b_, cdim_.nx, cdim_.ny, cdim_.nz);
            // project the right-hand side onto the range: subtract its mean over the live cells
            k_sum_partial<<<G, TB>>>(d_b_, d_part_, ncell_);
            Reduce(d_sum_, G);
            k_recenter<<<G, TB>>>(wp, d_b_, d_r_, d_sum_, d_count_, ncell_, d_part_);
            Reduce(d_nb2_, G);
            Solve(OP_P, 0.0f, 1.0f, ncell_, cdim_, true);
            k_correct<<<G, TB>>>(out_[0], out_[1], out_[2], wp, d_q_, cdim_.nx, cdim_.ny,
                                 cdim_.nz);
        }

        static W weights(const Level& L) { return W{L.w[0], L.w[1], L.w[2], L.p}; }

        void SmoothTiled(const Level& L, int op, float base, int first, bool do_dot,
                         const float* x, float* xout, const Level* coarse = nullptr,
                         bool x_zero = false)
        {
            const dim3 blk(TS, TS, TS);
            const dim3 grd((L.nz + TS - 1) / TS, (L.ny + TS - 1) / TS, (L.nx + TS - 1) / TS);
            if (do_dot) dot_blocks_ = grd.x * grd.y * grd.z;
            k_smooth_tiled<<<grd, blk>>>(weights(L), const_cast<float*>(x), L.b, L.nx, L.ny,
                                         L.nz, op, base, L.a, 1, first,
                                         coarse ? coarse->x : nullptr, coarse ? coarse->ny : 0,
                                         coarse ? coarse->nz : 0, xout, x_zero ? 1 : 0,
                                         do_dot ? d_part_ : nullptr);
        }

        void Smooth(const Level& L, int op, float base, int color)
        {
            const dim3 blk(SBX, SBY, SBZ);
            const dim3 grd((L.nz + SBX - 1) / SBX, (L.ny + SBY - 1) / SBY,
                           (L.nx + SBZ - 1) / SBZ);
            k_smooth<<<grd, blk>>>(weights(L), L.x, L.b, L.nx, L.ny, L.nz, op, base, L.a,
                                   color);
        }

        // V-cycle from level l; the last post-smoothing sweep of level 0 also sums z . r when
        // want_dot_ is set.
        void Vcycle(std::vector<Level>& lv, size_t l, int op, float base, float rscale, int s0,
                    int sdeep)
        {
            const Level& L = lv[l];
            if (l + 1 == lv.size()) {
                k_bottom<<<1, 512>>>(weights(L), L.x, L.b, L.nx, L.ny, L.nz, op, base, L.a,
                                     BOTTOM_SWEEPS);
                return;
            }
            const Level& C = lv[l + 1];
            const int s = (l == 0) ? s0 : sdeep;
            // level 0 smooths in the scratch L.x, from zero (so the first sweep reads nothing)
            if (l == 0)
                for (int q = 0; q < s; ++q)
                    SmoothTiled(L, op, base, 0, false, L.x, L.x, nullptr, q == 0);
            else for (int q = 0; q < s; ++q) { Smooth(L, op, base, 0); Smooth(L, op, base, 1); }
            k_restrict<<<C.nblk, TB>>>(weights(L), L.x, L.b, C.b, C.x, L.nx, L.ny, L.nz, C.nx,
                                       C.ny, C.nz, op, base, L.a, rscale);
            Vcycle(lv, l + 1, op, base, rscale, s0, sdeep);
            if (l == 0) {  // the first post sweep applies the prolongation and writes zout_
                for (int q = 0; q < s; ++q)
                    SmoothTiled(L, op, base, 1, want_dot_ && q == s - 1, q == 0 ? L.x : zout_,
                                zout_, q == 0 ? &C : nullptr);
            } else {
                k_prolong<<<L.nblk, TB>>>(L.x, C.x, L.nx, L.ny, L.nz, C.ny, C.nz);
                for (int q = 0; q < s; ++q) { Smooth(L, op, base, 1); Smooth(L, op, base, 0); }
            }
        }

        // z = M^-1 rhs (one V-cycle from zero) and dot_out = z . rhs.
        void Precondition(float* z, const float* rhs, int op, float base, long long n,
                          float* dot_out)
        {
            std::vector<Level>& lv = hier_[op];
            // level 0 smooths in the scratch d_zs_ and its first post sweep writes z (with no
            // coarse level, the bottom solver works on z in place, from zero)
            lv[0].x = (lv.size() == 1) ? z : d_zs_;
            zout_ = z;
            lv[0].b = const_cast<float*>(rhs);
            if (lv.size() == 1) ck(cudaMemsetAsync(z, 0, sizeof(float) * n), "cudaMemsetAsync");
            const float rscale = (op == OP_P) ? 0.5f : 0.125f;
            const int s0 = (op == OP_P) ? P_L0 : V_L0;
            const int sd = (op == OP_P) ? P_DEEP : V_DEEP;
            want_dot_ = true;
            dot_blocks_ = 0;
            Vcycle(lv, 0, op, base, rscale, s0, sd);
            want_dot_ = false;
            if (dot_blocks_ > 0) Reduce(dot_out, dot_blocks_);
            else Dot(rhs, z, dot_out, n);
        }

        // Sums the nb per-block partials in d_part_ into *out.
        void Reduce(float* out, int nb)
        {
            k_sum<<<SUMB, TB>>>(d_part_, d_part2_, nb);
            k_sum<<<1, TB>>>(d_part2_, out, SUMB);
        }

        float Fetch(const float* d)
        {
            float h = 0.0f;
            ck(cudaMemcpy(&h, d, sizeof(float), cudaMemcpyDeviceToHost), "D2H scalar");
            return h;
        }

        void Dot(const float* a, const float* b, float* out, long long n)
        {
            const int G = ngrid(n, TB);
            k_dot_partial<<<G, TB>>>(a, b, d_part_, n);
            Reduce(out, G);
        }

        // PCG for A q = b from q = 0, with d_r_ = b and *d_nb2_ = b . b already set. Stops on
        // the recurrence residual, then confirms with the true residual and restarts from it
        // if that is not yet below tol.
        void Solve(int op, float base, float a, long long n, const Dims& d, bool singular)
        {
            const int G = ngrid(n, TB);
            const W w0 = weights(hier_[op][0]);
            ck(cudaMemsetAsync(d_q_, 0, sizeof(float) * n), "cudaMemsetAsync");
            const float nb2 = Fetch(d_nb2_);
            if (!(nb2 > 0.0f)) return;
            const float thresh2 = tol_ * tol_ * nb2;
            int iters = 0;
            for (int restart = 0; restart < MAX_RESTARTS; ++restart) {
                Precondition(d_p_, d_r_, op, base, n, d_rz_);
                for (; iters < MAX_ITERS;) {
                    k_matvec_dot<<<G, TB>>>(w0, d_p_, d_ap_, d.nx, d.ny, d.nz, op, base, a,
                                            d_part_);
                    Reduce(d_pap_, G);
                    k_cg_update<<<G, TB>>>(d_q_, d_r_, d_p_, d_ap_, d_rz_, d_pap_, n, d_part_);
                    Reduce(d_rr_, G);
                    ++iters;
                    if (Fetch(d_rr_) < thresh2) break;
                    Precondition(d_z_, d_r_, op, base, n, d_rz2_);
                    k_cg_direction<<<G, TB>>>(d_p_, d_z_, d_rz2_, d_rz_, n);
                    std::swap(d_rz_, d_rz2_);
                }
                k_residual<<<G, TB>>>(w0, d_q_, d_b_, d_r_, d.nx, d.ny, d.nz, op, base, a,
                                      d_part_);
                Reduce(d_rr_, G);
                if (Fetch(d_rr_) < thresh2 || iters >= MAX_ITERS) break;
                if (singular) {  // keep the restarted residual in the range
                    k_sum_partial<<<G, TB>>>(d_r_, d_part_, n);
                    Reduce(d_sum_, G);
                    k_recenter<<<G, TB>>>(w0, d_r_, d_r_, d_sum_, d_count_, n, d_part_);
                }
            }
        }

        static void wdims(const Level& L, int f, int& a, int& b, int& c)
        {
            a = L.nx + (f == 0 ? 1 : 0);
            b = L.ny + (f == 1 ? 1 : 0);
            c = L.nz + (f == 2 ? 1 : 0);
        }

        void AllocHierarchy(int sys, Dims d, float a, bool scale_a, float* const w0[3])
        {
            std::vector<Level>& lv = hier_[sys];
            lv.clear();
            Level l0;
            l0.nx = d.nx; l0.ny = d.ny; l0.nz = d.nz;
            l0.n = (long long)d.nx * d.ny * d.nz;
            l0.a = a;
            l0.nblk = ngrid(l0.n, TB);
            ck(cudaMalloc(&l0.p, sizeof(char) * l0.n), "cudaMalloc kind");
            for (int f = 0; f < 3; ++f) {
                int d0, d1, d2; wdims(l0, f, d0, d1, d2);
                l0.w[f] = w0[f];
                l0.wn[f] = (long long)d0 * d1 * d2;
            }
            lv.push_back(l0);
            long long off = 0;
            while (std::min(std::min(lv.back().nx, lv.back().ny), lv.back().nz) >=
                   2 * MIN_COARSE) {
                const Level& f = lv.back();
                Level c;
                c.nx = (f.nx + 1) / 2; c.ny = (f.ny + 1) / 2; c.nz = (f.nz + 1) / 2;
                c.n = (long long)c.nx * c.ny * c.nz;
                c.a = scale_a ? f.a * 0.25f : f.a;
                c.nblk = ngrid(c.n, TB);
                if (off + c.n > pool_) break;
                c.x = d_poolx_ + off;
                c.b = d_poolb_ + off;
                off += c.n;
                for (int q = 0; q < 3; ++q) {
                    int d0, d1, d2; wdims(c, q, d0, d1, d2);
                    c.wn[q] = (long long)d0 * d1 * d2;
                    ck(cudaMalloc(&c.w[q], sizeof(float) * c.wn[q]), "cudaMalloc weights");
                }
                ck(cudaMalloc(&c.p, sizeof(char) * c.n), "cudaMalloc kind");
                lv.push_back(c);
            }
        }

        // Averages the weights down the hierarchy and classifies every level's rows. For the
        // pressure, level 0's classification also leaves the live-cell partial counts in d_part_.
        void FillHierarchy(int sys)
        {
            std::vector<Level>& lv = hier_[sys];
            for (size_t l = 1; l < lv.size(); ++l) {
                const Level& F = lv[l - 1];
                const Level& C = lv[l];
                for (int q = 0; q < 3; ++q) {
                    int fa, fb, fc, ca, cb, cc;
                    wdims(F, q, fa, fb, fc);
                    wdims(C, q, ca, cb, cc);
                    k_coarsen_w<<<ngrid(C.wn[q], TB), TB>>>(F.w[q], C.w[q], fa, fb, fc, ca, cb,
                                                            cc, q);
                }
            }
            for (size_t l = lv.size(); l-- > 0;)
                k_build_kind<<<lv[l].nblk, TB>>>(weights(lv[l]), lv[l].p, lv[l].nx, lv[l].ny,
                                                 lv[l].nz,
                                                 (sys == OP_P && l == 0) ? d_part_ : nullptr);
        }

        float alpha_ = 0.0f, h_ = 0.0f;  // nu dt / ds^2 and dt / ds
        Dims fdim_[3] = {}, udim_[3] = {}, cdim_ = {};
        long long fcnt_[3] = {0, 0, 0}, ucnt_[3] = {0, 0, 0};
        long long ncell_ = 0, pool_ = 0;
        int dot_blocks_ = 0;
        bool want_dot_ = false;
        float* zout_ = nullptr;  // where level 0's post-smoothing writes the preconditioned vector

        // aliases of the fixed buffers, set by allocate()
        float* in_[3] = {nullptr, nullptr, nullptr};
        float* out_[3] = {nullptr, nullptr, nullptr};
        float* wc_[3] = {nullptr, nullptr, nullptr};
        float* wv_[3][3] = {};
        float *d_b_ = nullptr, *d_q_ = nullptr, *d_r_ = nullptr, *d_p_ = nullptr,
              *d_ap_ = nullptr, *d_z_ = nullptr, *d_zs_ = nullptr, *d_poolx_ = nullptr,
              *d_poolb_ = nullptr,
              *d_part_ = nullptr, *d_part2_ = nullptr, *d_scalar_ = nullptr;
        float *d_nb2_ = nullptr, *d_rz_ = nullptr, *d_rz2_ = nullptr, *d_pap_ = nullptr,
              *d_rr_ = nullptr, *d_sum_ = nullptr, *d_count_ = nullptr;
        std::vector<Level> hier_[4];  // viscosity x, y, z and the pressure
    };

} // namespace ref_impl

PYBIND11_MODULE(stable_fluids_ref, m)
{
    m.doc() = "pybind11 + CUDA: one Stable Fluids step on a MAC grid";

    py::class_<ref_impl::StableFluids>(m, "StableFluids")
        .def(py::init<>())
        .def("input", &ref_impl::StableFluids::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("c_x"), py::arg("c_y"), py::arg("c_z"),
             py::arg("v_xx"), py::arg("v_xy"), py::arg("v_xz"),
             py::arg("v_yx"), py::arg("v_yy"), py::arg("v_yz"),
             py::arg("v_zx"), py::arg("v_zy"), py::arg("v_zz"),
             py::arg("nu"), py::arg("dt"), py::arg("len_y"), py::arg("tol"),
             "Input the three MAC velocity fields, the three cell-face weights"
             " the pressure system is built from and the nine dual-face "
             "weights the three viscosity systems are, and the kinematic "
             "viscosity nu, the timestep dt, len_y (ds = len_y / res_y) and "
             "the tolerance tol, copy the arrays to the device, keep the "
             "scalars, and allocate.")
        .def("exec", &ref_impl::StableFluids::exec,
             "Run one Stable Fluids step on the GPU and return its GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::StableFluids::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the stepped velocity fields back into numpy arrays.");
}
