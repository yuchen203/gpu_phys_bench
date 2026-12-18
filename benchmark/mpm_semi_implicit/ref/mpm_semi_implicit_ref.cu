#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <cub/cub.cuh>

#include <algorithm>
#include <climits>

namespace py = pybind11;

namespace ref_impl
{

    // Advances a set of MPM particles by one semi-implicit (linearised
    // backward Euler) time step: the particles scatter mass, momentum and
    // elastic force onto a cell-centered grid with a quadratic B-spline
    // kernel, the new grid velocity is solved for implicitly, and each
    // particle gathers back a new velocity and velocity gradient with which
    // its deformation gradient and position are advanced. The kernel, its
    // derivative, the constitutive model, the equation the solve must
    // satisfy and the update formulas are specified in the task description;
    // this block only pins the array formats. How the grid is stored
    // internally is unconstrained -- only the solved velocity it returns is.
    //
    // --- input format ------------------------------------------------------
    // The particle arrays are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z), in physical units
    //   par_u[c, n]  shape (3, num_particles): velocity of particle n
    //   par_F[r, n]  shape (9, num_particles): deformation gradient of
    //                particle n; row 3*a + b holds F[a][b], a and b over
    //                x, y, z
    //
    // The particle count is inferred from these shapes; the three arrays must
    // agree. The scalars are the cell resolution (res_x, res_y, res_z), the
    // physical y-length len_y, the timestep dt, the Lame parameters mu and la
    // (la stands for lambda, which C++ reserves), the particle mass p_mass,
    // the particle rest volume p_vol, and tol, the relative residual the
    // solve must reach. Dividing a position by ds = len_y / res_y
    // puts it in grid units, from which the base cell of a particle's 3x3x3
    // stencil is floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // The particle state after the step, in the same particle order as the
    // input: the new positions (3, num_particles), the new velocities
    // (3, num_particles), and the new deformation gradients
    // (9, num_particles) in the same row 3*a + b layout. Alongside it, the
    // grid velocity the solve settled on -- o_ux, o_uy, o_uz, each of shape
    // (res_x, res_y, res_z), zero at cells with no mass. It must be the same
    // field the particles gathered from: the solve's residual is defined on it.
    // Nothing is written to disk: the caller supplies the destination arrays
    // and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // One semi-implicit MPM step. Particles are sorted by tile of 4x4x4 cells
    // and, inside a tile, by stencil base cell (k_bucket_idx, k_cell_reorder);
    // the grid lives only on the particle cells' bounding box grown by one
    // cell, as planes of box cells. k_p2g_inertia scatters mass and momentum;
    // k_prepare scatters the elastic force and the Jacobi diagonal of K and
    // writes each particle's compact CG record (stencil offset packed into two
    // words, plus the six entries of 2 mu p_vol/ds^2 F F^T, from which the
    // definiteness-fixed K q contribution and its volumetric part follow);
    // k_kapply applies K per tile from those records; the CG vector kernels
    // reduce their dot products in two levels with Kahan-compensated sums.
    constexpr int TS = 4;
    constexpr int LS = TS + 2;
    constexpr int NL = LS * LS * LS;
    constexpr int TC = TS * TS * TS;
    constexpr int kSortBlock = 256;
    constexpr int kTileBlock = TC;
    constexpr int kKapplyBlock = TC;
    constexpr int kKapplyBlocksPerSM = 8;
    constexpr int kReorderBlock = TC;
    constexpr int kMaxRounds = 512;

    constexpr int SPZ = 8;
    constexpr int SPY = 68;
    constexpr int SNL = LS * SPY;
    __device__ __forceinline__ int spad(int x, int y, int z) { return x * SPY + y * SPZ + z; }
    constexpr int kGridBlock = 512;
    constexpr int kGatherBlock = 256;
    constexpr int kDotBlocks = 2048;

    struct Kahan {
        float sum, c;
        __device__ __forceinline__ Kahan() : sum(0.0f), c(0.0f) {}
        __device__ __forceinline__ void add(float v) {
            const float y = v - c;
            const float t = sum + y;
            c = (t - sum) - y;
            sum = t;
        }
    };
    constexpr int kCgRecFloats = 8;
    constexpr float kFracScale = 524287.0f;

    __device__ __forceinline__ unsigned int quant_frac(float t) {
        return (unsigned int)__float2int_rn(fminf(fmaxf((t - 0.5f) * kFracScale, 0.0f),
                                                  kFracScale));
    }

    __device__ __forceinline__ void pack_pos(float tx, float ty, float tz, int lc, float& w0,
                                             float& w1) {
        const unsigned int ux = quant_frac(tx), uy = quant_frac(ty), uz = quant_frac(tz);
        w0 = __uint_as_float(ux | (uy << 19));
        w1 = __uint_as_float((uy >> 13) | (uz << 6) | ((unsigned int)lc << 25));
    }

    __device__ __forceinline__ void unpack_pos(float w0, float w1, float& tx, float& ty,
                                               float& tz, int& lc) {
        const unsigned int a = __float_as_uint(w0), b = __float_as_uint(w1);
        const float inv = 1.0f / kFracScale;
        tx = fmaf((float)(a & 0x7ffffu), inv, 0.5f);
        ty = fmaf((float)(((a >> 19) & 0x1fffu) | ((b & 0x3fu) << 13)), inv, 0.5f);
        tz = fmaf((float)((b >> 6) & 0x7ffffu), inv, 0.5f);
        lc = (int)(b >> 25);
    }
    constexpr int kCgMax = 400;

    struct TileDims {
        int nx, ny, nz;
    };

    __device__ __forceinline__ float grid_coord(float p, float inv_ds) {
        return __fmul_rn(p, inv_ds);
    }

    __device__ __forceinline__ int tile_of(float gx, float gy, float gz, int rx, int ry, int rz,
                                           TileDims td) {
        const int i = min(max((int)floorf(gx), 0), rx - 1) / TS;
        const int j = min(max((int)floorf(gy), 0), ry - 1) / TS;
        const int k = min(max((int)floorf(gz), 0), rz - 1) / TS;
        return (i * td.ny + j) * td.nz + k;
    }

    __device__ __forceinline__ void box_of(const int* __restrict__ bb, int rx, int ry, int rz,
                                           int& x0, int& y0, int& z0, int& nx, int& ny, int& nz) {
        const int res[3] = {rx, ry, rz};
        int lo[3], hi[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            lo[c] = max(bb[c] - 1, 0);
            hi[c] = min(bb[3 + c] + 1, res[c] - 1);
            if (hi[c] < lo[c]) { lo[c] = 0; hi[c] = res[c] - 1; }
        }
        x0 = lo[0]; y0 = lo[1]; z0 = lo[2];
        nx = hi[0] - lo[0] + 1; ny = hi[1] - lo[1] + 1; nz = hi[2] - lo[2] + 1;
    }

    // Quadratic B-spline weights and derivatives (grid units) of the three
    // stencil cells, t being the particle's offset from the base cell's centre.
    __device__ __forceinline__ void bspline(float t, float w[3], float dw[3]) {
        w[0] = 0.5f * (1.5f - t) * (1.5f - t);
        w[1] = 0.75f - (t - 1.0f) * (t - 1.0f);
        w[2] = 0.5f * (t - 0.5f) * (t - 0.5f);
        dw[0] = t - 1.5f;
        dw[1] = -2.0f * (t - 1.0f);
        dw[2] = t - 0.5f;
    }

    __device__ __forceinline__ void shared_add3(float* p0, float* p1, float* p2, float v0,
                                                float v1, float v2) {
        unsigned int* q0 = reinterpret_cast<unsigned int*>(p0);
        unsigned int* q1 = reinterpret_cast<unsigned int*>(p1);
        unsigned int* q2 = reinterpret_cast<unsigned int*>(p2);
        const unsigned int e0 = *q0, e1 = *q1, e2 = *q2;
        const unsigned int r0 = atomicCAS(q0, e0, __float_as_uint(__uint_as_float(e0) + v0));
        const unsigned int r1 = atomicCAS(q1, e1, __float_as_uint(__uint_as_float(e1) + v1));
        const unsigned int r2 = atomicCAS(q2, e2, __float_as_uint(__uint_as_float(e2) + v2));
        if (r0 != e0) atomicAdd(p0, v0);
        if (r1 != e1) atomicAdd(p1, v1);
        if (r2 != e2) atomicAdd(p2, v2);
    }

    __device__ __forceinline__ float det3(const float m[9]) {
        return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
             + m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    __device__ __forceinline__ void inv3(const float m[9], float out[9]) {
        const float d = det3(m);
        const float id = __frcp_rn(d);
        out[0] = (m[4] * m[8] - m[5] * m[7]) * id;
        out[1] = (m[2] * m[7] - m[1] * m[8]) * id;
        out[2] = (m[1] * m[5] - m[2] * m[4]) * id;
        out[3] = (m[5] * m[6] - m[3] * m[8]) * id;
        out[4] = (m[0] * m[8] - m[2] * m[6]) * id;
        out[5] = (m[2] * m[3] - m[0] * m[5]) * id;
        out[6] = (m[3] * m[7] - m[4] * m[6]) * id;
        out[7] = (m[1] * m[6] - m[0] * m[7]) * id;
        out[8] = (m[0] * m[4] - m[1] * m[3]) * id;
    }

    // Rotation factor of F = R S (det F > 0) by Newton's iteration
    // X <- (g X + X^-T / g) / 2, with Frobenius-norm scaling g while far from
    // convergence so any conditioning converges in a few steps, stopped once a
    // step moves X by less than 1e-4 of its norm (the error after that step is
    // then at FP32 rounding, the iteration converging quadratically).
    __device__ __forceinline__ void polar3(const float F[9], float R[9])
    {
        float X[9], XI[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) X[i] = F[i];
        bool scale = true;
        for (int it = 0; it < 40; ++it)
        {
            inv3(X, XI);
            float g = 1.0f;
            if (scale)
            {
                float nx = 0.0f, ni = 0.0f;
#pragma unroll
                for (int i = 0; i < 9; ++i)
                {
                    nx = fmaf(X[i], X[i], nx);
                    ni = fmaf(XI[i], XI[i], ni);
                }
                g = sqrtf(sqrtf(ni / nx));
            }
            const float hg = 0.5f * g, hi = 0.5f / g;
            float d2 = 0.0f, n2 = 0.0f;
#pragma unroll
            for (int r = 0; r < 3; ++r)
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    const float v = hg * X[r * 3 + c] + hi * XI[c * 3 + r];
                    const float dv = v - X[r * 3 + c];
                    d2 = fmaf(dv, dv, d2);
                    n2 = fmaf(v, v, n2);
                    X[r * 3 + c] = v;
                }
            if (d2 <= 1e-8f * n2)
                break;
            if (d2 <= 1e-4f * n2)
                scale = false;
        }
#pragma unroll
        for (int i = 0; i < 9; ++i) R[i] = X[i];
    }

    __device__ __forceinline__ void cof3(const float F[9], float C[9]) {
        C[0] = F[4] * F[8] - F[7] * F[5];
        C[3] = F[7] * F[2] - F[1] * F[8];
        C[6] = F[1] * F[5] - F[4] * F[2];
        C[1] = F[5] * F[6] - F[8] * F[3];
        C[4] = F[8] * F[0] - F[2] * F[6];
        C[7] = F[2] * F[3] - F[5] * F[0];
        C[2] = F[3] * F[7] - F[6] * F[4];
        C[5] = F[6] * F[1] - F[0] * F[7];
        C[8] = F[0] * F[4] - F[3] * F[1];
    }

    __device__ __forceinline__ void pk1(const float F[9], const float R[9], float mu, float la,
                                        float P[9]) {
        float C[9];
        cof3(F, C);
        const float J = F[0] * C[0] + F[3] * C[3] + F[6] * C[6];
        const float c = la * (J - 1.0f);
#pragma unroll
        for (int i = 0; i < 9; ++i) P[i] = 2.0f * mu * (F[i] - R[i]) + c * C[i];
    }

    __device__ __forceinline__ void dpk1(const float F[9], const float dF[9],
                                         float mu, float la, float dP[9]) {
        float C[9];
        cof3(F, C);
        float cdF = 0.0f;
#pragma unroll
        for (int i = 0; i < 9; ++i) cdF = fmaf(C[i], dF[i], cdF);
#pragma unroll
        for (int i = 0; i < 9; ++i) dP[i] = 2.0f * mu * dF[i] + la * cdF * C[i];
    }

    __global__ __launch_bounds__(kSortBlock) void k_tile_histogram(
        const float* __restrict__ par_p, int n, float inv_ds, int rx, int ry, int rz, TileDims td,
        unsigned int* __restrict__ counts, int* __restrict__ bb) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        int lo[3] = {INT_MAX, INT_MAX, INT_MAX};
        int hi[3] = {INT_MIN, INT_MIN, INT_MIN};
        if (i < n) {
            const int res[3] = {rx, ry, rz};
            int cell[3];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                cell[c] = min(max((int)floorf(grid_coord(par_p[(long long)c * n + i], inv_ds)), 0),
                              res[c] - 1);
                lo[c] = cell[c];
                hi[c] = cell[c];
            }
            atomicAdd(&counts[((cell[0] / TS) * td.ny + (cell[1] / TS)) * td.nz + (cell[2] / TS)],
                      1u);
        }
        __shared__ int slo[3][kSortBlock / 32], shi[3][kSortBlock / 32];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lo[c] = min(lo[c], __shfl_down_sync(0xffffffffu, lo[c], o));
                hi[c] = max(hi[c], __shfl_down_sync(0xffffffffu, hi[c], o));
            }
            if ((threadIdx.x & 31u) == 0u) {
                slo[c][threadIdx.x >> 5] = lo[c];
                shi[c][threadIdx.x >> 5] = hi[c];
            }
        }
        __syncthreads();
        if (threadIdx.x < 3) {
            const int c = threadIdx.x;
            int l = INT_MAX, h = INT_MIN;
#pragma unroll
            for (int w = 0; w < kSortBlock / 32; ++w) { l = min(l, slo[c][w]); h = max(h, shi[c][w]); }
            atomicMin(&bb[c], l);
            atomicMax(&bb[3 + c], h);
        }
    }

    // Packs each particle's position, velocity and deformation gradient (read
    // from the SoA input rows) into one 64-byte AoS record
    // {x, y, z, v_x | v_y, v_z, F00, F01 | F02, F10, F11, F12 | F20, F21, F22, 0},
    // in input order; the tile kernels gather these through the sorted order.
    __global__ void k_pack_aos(const float* __restrict__ par_p, const float* __restrict__ par_u,
                               const float* __restrict__ par_F, int n, float4* __restrict__ aos) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float f[9];
#pragma unroll
        for (int r = 0; r < 9; ++r) f[r] = par_F[(size_t)r * n + i];
        float4* d = aos + (size_t)i * 4;
        d[0] = make_float4(par_p[i], par_p[i + n], par_p[i + 2 * n], par_u[i]);
        d[1] = make_float4(par_u[i + n], par_u[i + 2 * n], f[0], f[1]);
        d[2] = make_float4(f[2], f[3], f[4], f[5]);
        d[3] = make_float4(f[6], f[7], f[8], 0.0f);
    }

    __global__ void k_clear_flag(float* __restrict__ scal) { scal[4] = 0.0f; }

    __global__ void k_box_init(int* __restrict__ bb, int rx, int ry, int rz) {
        bb[0] = rx; bb[1] = ry; bb[2] = rz;
        bb[3] = -1; bb[4] = -1; bb[5] = -1;
    }

    __device__ __forceinline__ int local_cell(float gx, float gy, float gz, int tx, int ty,
                                              int tz) {
        const int bx = min(max((int)floorf(gx - (float)(tx * TS - 1) - 1.0f), 0), TS - 1);
        const int by = min(max((int)floorf(gy - (float)(ty * TS - 1) - 1.0f), 0), TS - 1);
        const int bz = min(max((int)floorf(gz - (float)(tz * TS - 1) - 1.0f), 0), TS - 1);
        return (bx * TS + by) * TS + bz;
    }

    __global__ void k_bucket_idx(const float* __restrict__ par_p, int n, float inv_ds, int rx,
                                 int ry, int rz, TileDims td, unsigned int* __restrict__ cursor,
                                 int* __restrict__ order, bool pack) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float gx = grid_coord(par_p[i], inv_ds), gy = grid_coord(par_p[i + n], inv_ds),
                    gz = grid_coord(par_p[i + 2 * n], inv_ds);
        const int t = tile_of(gx, gy, gz, rx, ry, rz, td);
        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        const int lc = pack ? local_cell(gx, gy, gz, tx, ty, tz) : 0;
        order[atomicAdd(&cursor[t], 1u)] = i | (lc << 26);
    }

    __global__ __launch_bounds__(kReorderBlock) void k_cell_reorder(
        int n, const unsigned int* __restrict__ starts, const unsigned int* __restrict__ counts,
        const int* __restrict__ order, int* __restrict__ order2) {
        __shared__ unsigned int ccnt[TC];
        __shared__ unsigned int cur[TC];
        __shared__ int rank[TC];
        __shared__ int A[kMaxRounds];
        __shared__ int s_maxc;
        const int t = blockIdx.x;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];
        if (threadIdx.x == 0) s_maxc = 0;
        for (int i = threadIdx.x; i < TC; i += blockDim.x) { ccnt[i] = 0u; cur[i] = 0u; }
        __syncthreads();

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x)
            atomicAdd(&ccnt[(unsigned)order[st + p] >> 26], 1u);
        __syncthreads();

        if (threadIdx.x < TC) {
            const unsigned int mc = ccnt[threadIdx.x];
            int r = 0;
            for (int c = 0; c < TC; ++c) {
                const unsigned int oc = ccnt[c];
                if (oc > mc || (oc == mc && c < (int)threadIdx.x)) ++r;
            }
            rank[threadIdx.x] = r;
            atomicMax(&s_maxc, (int)mc);
        }
        __syncthreads();
        const int maxc = s_maxc;
        if (maxc > kMaxRounds) {
            for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x)
                order2[st + p] = order[st + p] & 0x03ffffff;
            return;
        }
        for (int k = threadIdx.x; k < maxc; k += blockDim.x) {
            int m = 0;
            for (int c = 0; c < TC; ++c) m += (ccnt[c] > (unsigned)k);
            A[k] = m;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int acc = 0;
            for (int k = 0; k < maxc; ++k) { const int m = A[k]; A[k] = acc; acc += m; }
        }
        __syncthreads();

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
            const int e = order[st + p];
            const int lc = (unsigned)e >> 26;
            const unsigned int k = atomicAdd(&cur[lc], 1u);
            order2[st + A[k] + rank[lc]] = e & 0x03ffffff;
        }
    }

    __device__ __forceinline__ long long box_cells(const int* __restrict__ bb, int rx, int ry,
                                                   int rz) {
        int x0, y0, z0, nx, ny, nz;
        box_of(bb, rx, ry, rz, x0, y0, z0, nx, ny, nz);
        return (long long)nx * ny * nz;
    }

    __global__ void k_clear_planes(float* __restrict__ g, int nplanes,
                                   const int* __restrict__ bb, int rx, int ry, int rz) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb * nplanes;
             i += stride)
            g[i] = 0.0f;
    }

    __global__ void k_init_v(float* __restrict__ acc, const int* __restrict__ bb, int rx,
                             int ry, int rz, float* __restrict__ mass,
                             float* __restrict__ v0) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
            const float m = acc[i];
            const float im = (m > 0.0f) ? __frcp_rn(m) : 0.0f;
            mass[i] = m;
            v0[i] = acc[nb + i] * im;
            v0[nb + i] = acc[2 * nb + i] * im;
            v0[2 * nb + i] = acc[3 * nb + i] * im;
            acc[i] = 0.0f; acc[nb + i] = 0.0f; acc[2 * nb + i] = 0.0f;
        }
    }

    __global__ void k_rhs_init(float* __restrict__ v, const float* __restrict__ v0,
                               float* __restrict__ kacc, const float* __restrict__ mass,
                               const int* __restrict__ bb, int rx, int ry, int rz, float dt,
                               float* __restrict__ diag, float* __restrict__ invp,
                               float* __restrict__ s, float* __restrict__ q,
                               float* __restrict__ part, float* __restrict__ part2) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const long long stride = (long long)gridDim.x * blockDim.x;
        Kahan acc, acc2;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
            const float m = mass[i];
            const bool on = (m > 0.0f);
            float sn = 0.0f, sp = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const long long o = (long long)c * nb + i;
                const float sv = on ? (m * v0[o] - dt * kacc[o]) : 0.0f;
                const float pv = on ? 1.0f / (m + dt * dt * diag[o]) : 0.0f;
                invp[o] = pv;
                s[o] = sv;
                q[o] = sv * pv;
                v[o] = 0.0f;
                kacc[o] = 0.0f;
                diag[o] = 0.0f;
                sp += sv * sv * pv;
                sn += sv * sv;
            }
            acc.add(sp);
            acc2.add(sn);
        }
        typedef cub::BlockReduce<float, kGridBlock> BR;
        __shared__ typename BR::TempStorage tmp;
        const float tot = BR(tmp).Sum(acc.sum);
        if (threadIdx.x == 0) part[blockIdx.x] = tot;
        __syncthreads();
        const float tot2 = BR(tmp).Sum(acc2.sum);
        if (threadIdx.x == 0) part2[blockIdx.x] = tot2;
    }

    __global__ void k_ap_finish(const float* __restrict__ q, float* __restrict__ kacc,
                                const float* __restrict__ mass,
                                const int* __restrict__ bb, int rx, int ry, int rz, float dt2,
                                float* __restrict__ ap, float* __restrict__ part) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const long long stride = (long long)gridDim.x * blockDim.x;
        Kahan acc;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
            const float m = mass[i];
            const float on = (m > 0.0f) ? 1.0f : 0.0f;
            float d = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const long long o = (long long)c * nb + i;
                const float qq = q[o];
                const float av = on * (m * qq + dt2 * kacc[o]);
                ap[o] = av;
                kacc[o] = 0.0f;
                d += qq * av;
            }
            acc.add(d);
        }
        typedef cub::BlockReduce<float, kGridBlock> BR;
        __shared__ typename BR::TempStorage tmp;
        const float tot = BR(tmp).Sum(acc.sum);
        if (threadIdx.x == 0) part[blockIdx.x] = tot;
    }

    __global__ void k_dot_final(const float* __restrict__ part, int nblocks, float* __restrict__ out,
                                int slot) {
        Kahan acc;
        for (int i = threadIdx.x; i < nblocks; i += blockDim.x) acc.add(part[i]);
        typedef cub::BlockReduce<float, 256> BR;
        __shared__ typename BR::TempStorage tmp;
        const float tot = BR(tmp).Sum(acc.sum);
        if (threadIdx.x == 0) {
            out[slot] = tot;
            if (slot == 1 && !(tot > 0.0f)) out[4] = 1.0f;
        }
    }

    __global__ void k_cg_update(float* __restrict__ dv, float* __restrict__ s,
                                const float* __restrict__ q, const float* __restrict__ ap,
                                const float* __restrict__ invp, const int* __restrict__ bb,
                                int rx, int ry, int rz,
                                const float* __restrict__ scal, float* __restrict__ part,
                                float* __restrict__ part2) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const float alpha = (scal[4] > 0.0f || !(scal[1] > 0.0f)) ? 0.0f : (scal[0] / scal[1]);
        const long long stride = (long long)gridDim.x * blockDim.x;
        Kahan acc, acc2;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride) {
            float sp = 0.0f, sn = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const long long o = (long long)c * nb + i;
                dv[o] += alpha * q[o];
                const float ss = s[o] - alpha * ap[o];
                s[o] = ss;
                sp += ss * ss * invp[o];
                sn += ss * ss;
            }
            acc.add(sp);
            acc2.add(sn);
        }
        typedef cub::BlockReduce<float, kGridBlock> BR;
        __shared__ typename BR::TempStorage tmp;
        const float tot = BR(tmp).Sum(acc.sum);
        if (threadIdx.x == 0) part[blockIdx.x] = tot;
        __syncthreads();
        const float tot2 = BR(tmp).Sum(acc2.sum);
        if (threadIdx.x == 0) part2[blockIdx.x] = tot2;
    }

    __global__ void k_cg_dir(float* __restrict__ q, const float* __restrict__ s,
                             const float* __restrict__ invp, const int* __restrict__ bb,
                             int rx, int ry, int rz, float* __restrict__ scal) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const float beta = (scal[4] > 0.0f || !(scal[0] > 0.0f)) ? 0.0f : (scal[2] / scal[0]);
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb * 3;
             i += stride)
            q[i] = s[i] * invp[i] + beta * q[i];
    }

    __global__ void k_cg_advance(float* __restrict__ scal) { scal[0] = scal[2]; }

    __global__ __launch_bounds__(kTileBlock) void k_p2g_inertia(
        const float4* __restrict__ aos, const int* __restrict__ order,
        const unsigned int* __restrict__ starts, const unsigned int* __restrict__ counts,
        float* __restrict__ acc, const int* __restrict__ bb, int rx, int ry, int rz, TileDims td,
        float inv_ds, float p_mass) {
        __shared__ float sh[4 * SNL];
        const int t = blockIdx.x;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];
        for (int i = threadIdx.x; i < 4 * SNL; i += blockDim.x) sh[i] = 0.0f;
        __syncthreads();

        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        const float ox = (float)(tx * TS - 1), oy = (float)(ty * TS - 1), oz = (float)(tz * TS - 1);

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
            const long long a4 = (long long)order[st + p] * 4;
            const float4 q0 = aos[a4];
            const float4 q1 = aos[a4 + 1];
            const float A[3] = {p_mass * q0.w, p_mass * q1.x, p_mass * q1.y};

            const float lx = grid_coord(q0.x, inv_ds) - ox, ly = grid_coord(q0.y, inv_ds) - oy,
                        lz = grid_coord(q0.z, inv_ds) - oz;
            const int bx = min(max((int)floorf(lx - 1.0f), 0), TS - 1),
                      by = min(max((int)floorf(ly - 1.0f), 0), TS - 1),
                      bz = min(max((int)floorf(lz - 1.0f), 0), TS - 1);
            float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
            bspline(lx - (float)bx - 0.5f, wx, dwx);
            bspline(ly - (float)by - 0.5f, wy, dwy);
            bspline(lz - (float)bz - 0.5f, wz, dwz);
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const float wab = wx[a] * wy[b];
                    const int row = spad(bx + a, by + b, bz);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const float wt = wab * wz[c];
                        const int o = row + c;
                        atomicAdd(sh + o, wt * p_mass);
                        atomicAdd(sh + SNL + o, wt * A[0]);
                        atomicAdd(sh + 2 * SNL + o, wt * A[1]);
                        atomicAdd(sh + 3 * SNL + o, wt * A[2]);
                    }
                }
        }
        __syncthreads();

        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const int cx0 = tx * TS - 1, cy0 = ty * TS - 1, cz0 = tz * TS - 1;
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const int lz2 = i % LS, ly2 = (i / LS) % LS, lx2 = i / (LS * LS);
            const int si = spad(lx2, ly2, lz2);
            const float m = sh[si], q0 = sh[SNL + si], q1 = sh[2 * SNL + si], q2 = sh[3 * SNL + si];
            if (m == 0.0f && q0 == 0.0f && q1 == 0.0f && q2 == 0.0f) continue;
            const int gi = cx0 + lx2, gj = cy0 + ly2, gk = cz0 + lz2;
            if (gi < 0 || gi >= rx || gj < 0 || gj >= ry || gk < 0 || gk >= rz) continue;
            const long long nb = (long long)bnx * bny * bnz;
            const long long o = (((long long)(gi - x0) * bny) + (gj - y0)) * bnz + (gk - z0);
            atomicAdd(acc + o, m);
            atomicAdd(acc + nb + o, q0);
            atomicAdd(acc + 2 * nb + o, q1);
            atomicAdd(acc + 3 * nb + o, q2);
        }
    }

    __global__ __launch_bounds__(kTileBlock) void k_prepare(
        const float4* __restrict__ aos, const int* __restrict__ order,
        const unsigned int* __restrict__ starts, const unsigned int* __restrict__ counts,
        float* __restrict__ kacc, float* __restrict__ diag, float4* __restrict__ rec,
        const int* __restrict__ bb, int rx, int ry, int rz, TileDims td, float inv_ds,
        float mu, float la, float p_vol, int n) {
        __shared__ float sh[6 * SNL];
        const int t = blockIdx.x;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];
        for (int i = threadIdx.x; i < 6 * SNL; i += blockDim.x) sh[i] = 0.0f;
        __syncthreads();

        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        const float ox = (float)(tx * TS - 1), oy = (float)(ty * TS - 1), oz = (float)(tz * TS - 1);

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
            const long long a4 = (long long)order[st + p] * 4;
            const float4 q0 = aos[a4];
            const float4 q1 = aos[a4 + 1];
            const float4 q2 = aos[a4 + 2];
            const float4 q3 = aos[a4 + 3];
            const float F0[9] = {q1.z, q1.w, q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z};

            const float lx = grid_coord(q0.x, inv_ds) - ox, ly = grid_coord(q0.y, inv_ds) - oy,
                        lz = grid_coord(q0.z, inv_ds) - oz;
            const int bx = min(max((int)floorf(lx - 1.0f), 0), TS - 1),
                      by = min(max((int)floorf(ly - 1.0f), 0), TS - 1),
                      bz = min(max((int)floorf(lz - 1.0f), 0), TS - 1);
            float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
            bspline(lx - (float)bx - 0.5f, wx, dwx);
            bspline(ly - (float)by - 0.5f, wy, dwy);
            bspline(lz - (float)bz - 0.5f, wz, dwz);

            float R[9];
            polar3(F0, R);

            const unsigned int rb = st + p;

            float P[9], B[9], Cf[9];
            pk1(F0, R, mu, la, P);
            cof3(F0, Cf);
            float H[6];
            H[0] = 2.0f * mu * (F0[0]*F0[0] + F0[1]*F0[1] + F0[2]*F0[2]);
            H[1] = 2.0f * mu * (F0[0]*F0[3] + F0[1]*F0[4] + F0[2]*F0[5]);
            H[2] = 2.0f * mu * (F0[0]*F0[6] + F0[1]*F0[7] + F0[2]*F0[8]);
            H[3] = 2.0f * mu * (F0[3]*F0[3] + F0[4]*F0[4] + F0[5]*F0[5]);
            H[4] = 2.0f * mu * (F0[3]*F0[6] + F0[4]*F0[7] + F0[5]*F0[8]);
            H[5] = 2.0f * mu * (F0[6]*F0[6] + F0[7]*F0[7] + F0[8]*F0[8]);
            const float dscale = p_vol * inv_ds * inv_ds;
            float w0, w1;
            pack_pos(lx - (float)bx - 0.5f, ly - (float)by - 0.5f, lz - (float)bz - 0.5f,
                     (bx * TS + by) * TS + bz, w0, w1);
            rec[rb] = make_float4(w0, w1, dscale * H[0], dscale * H[1]);
            rec[(size_t)n + rb] = make_float4(dscale * H[2], dscale * H[3],
                                              dscale * H[4], dscale * H[5]);
#pragma unroll
            for (int r = 0; r < 3; ++r)
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    B[r * 3 + c] = (p_vol * inv_ds)
                        * (P[r * 3 + 0] * F0[c * 3 + 0] + P[r * 3 + 1] * F0[c * 3 + 1]
                           + P[r * 3 + 2] * F0[c * 3 + 2]);
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const float wab = wx[a] * wy[b], dxy = dwx[a] * wy[b], xdy = wx[a] * dwy[b];
                    const float m0 = B[0] * dxy + B[1] * xdy, e0 = B[2] * wab;
                    const float m1 = B[3] * dxy + B[4] * xdy, e1 = B[5] * wab;
                    const float m2 = B[6] * dxy + B[7] * xdy, e2 = B[8] * wab;
                    const int row = spad(bx + a, by + b, bz);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const int o = row + c;
                        atomicAdd(sh + o, m0 * wz[c] + e0 * dwz[c]);
                        atomicAdd(sh + SNL + o, m1 * wz[c] + e1 * dwz[c]);
                        atomicAdd(sh + 2 * SNL + o, m2 * wz[c] + e2 * dwz[c]);
                        const float g0 = dxy * wz[c], g1 = xdy * wz[c], g2 = wab * dwz[c];
                        float y[3], cy[3];
#pragma unroll
                        for (int r2 = 0; r2 < 3; ++r2)
                            y[r2] = F0[0 * 3 + r2] * g0 + F0[1 * 3 + r2] * g1 + F0[2 * 3 + r2] * g2;
                        const float yy = y[0] * y[0] + y[1] * y[1] + y[2] * y[2];
#pragma unroll
                        for (int r2 = 0; r2 < 3; ++r2)
                            cy[r2] = Cf[r2 * 3 + 0] * y[0] + Cf[r2 * 3 + 1] * y[1]
                                   + Cf[r2 * 3 + 2] * y[2];
                        atomicAdd(sh + 3 * SNL + o, dscale * (2.0f * mu * yy + la * cy[0] * cy[0]));
                        atomicAdd(sh + 4 * SNL + o, dscale * (2.0f * mu * yy + la * cy[1] * cy[1]));
                        atomicAdd(sh + 5 * SNL + o, dscale * (2.0f * mu * yy + la * cy[2] * cy[2]));
                    }
                }
        }
        __syncthreads();

        const int cx0 = tx * TS - 1, cy0 = ty * TS - 1, cz0 = tz * TS - 1;
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const int lz2 = i % LS, ly2 = (i / LS) % LS, lx2 = i / (LS * LS);
            const int si = spad(lx2, ly2, lz2);
            const float a0 = sh[si], a1 = sh[SNL + si], a2 = sh[2 * SNL + si];
            const float d0 = sh[3 * SNL + si], d1 = sh[4 * SNL + si], d2 = sh[5 * SNL + si];
            if (a0 == 0.0f && a1 == 0.0f && a2 == 0.0f && d0 == 0.0f) continue;
            const int gi = cx0 + lx2, gj = cy0 + ly2, gk = cz0 + lz2;
            if (gi < 0 || gi >= rx || gj < 0 || gj >= ry || gk < 0 || gk >= rz) continue;
            const long long nb = (long long)bnx * bny * bnz;
            const long long o = (((long long)(gi - x0) * bny) + (gj - y0)) * bnz + (gk - z0);
            atomicAdd(kacc + o, a0);
            atomicAdd(kacc + nb + o, a1);
            atomicAdd(kacc + 2 * nb + o, a2);
            atomicAdd(diag + o, d0);
            atomicAdd(diag + nb + o, d1);
            atomicAdd(diag + 2 * nb + o, d2);
        }
    }

    template <int NP>
    __device__ __forceinline__ void kapply_batch(const float* __restrict__ tile_q,
                                                 float* __restrict__ sh, const float4* c0,
                                                 const float4* c1, float lfac, int bx, int by,
                                                 int bz, const float* tv) {
        float wx[NP][3], wy[NP][3], wz[NP][3], dwx[NP][3], dwy[NP][3], dwz[NP][3];
        float H[NP][9], volcoef[NP], dC[NP][9];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            bspline(tv[3 * p + 0], wx[p], dwx[p]);
            bspline(tv[3 * p + 1], wy[p], dwy[p]);
            bspline(tv[3 * p + 2], wz[p], dwz[p]);
            const float h[9] = {c0[p].z, c0[p].w, c1[p].x, c0[p].w, c1[p].y,
                                c1[p].z, c1[p].x, c1[p].z, c1[p].w};
#pragma unroll
            for (int i = 0; i < 9; ++i) H[p][i] = h[i];
            volcoef[p] = lfac * (h[0] * (h[4] * h[8] - h[5] * h[7])
                               - h[1] * (h[3] * h[8] - h[5] * h[6])
                               + h[2] * (h[3] * h[7] - h[4] * h[6]));
#pragma unroll
            for (int i = 0; i < 9; ++i) dC[p][i] = 0.0f;
        }

        const float* base = tile_q + spad(bx, by, bz);
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                const float* col = base + a * SPY + b * SPZ;
                float ux[3], uy[3], uz[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    ux[c] = col[c]; uy[c] = col[SNL + c]; uz[c] = col[2 * SNL + c];
                }
#pragma unroll
                for (int p = 0; p < NP; ++p) {
                    float gx = 0.f, gy = 0.f, gz = 0.f, dx = 0.f, dy = 0.f, dz = 0.f;
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        gx = fmaf(wz[p][c], ux[c], gx); gy = fmaf(wz[p][c], uy[c], gy);
                        gz = fmaf(wz[p][c], uz[c], gz);
                        dx = fmaf(dwz[p][c], ux[c], dx); dy = fmaf(dwz[p][c], uy[c], dy);
                        dz = fmaf(dwz[p][c], uz[c], dz);
                    }
                    const float wab = wx[p][a] * wy[p][b], dxy = dwx[p][a] * wy[p][b],
                                xdy = wx[p][a] * dwy[p][b];
                    dC[p][0] = fmaf(gx, dxy, dC[p][0]); dC[p][1] = fmaf(gx, xdy, dC[p][1]);
                    dC[p][2] = fmaf(dx, wab, dC[p][2]);
                    dC[p][3] = fmaf(gy, dxy, dC[p][3]); dC[p][4] = fmaf(gy, xdy, dC[p][4]);
                    dC[p][5] = fmaf(dy, wab, dC[p][5]);
                    dC[p][6] = fmaf(gz, dxy, dC[p][6]); dC[p][7] = fmaf(gz, xdy, dC[p][7]);
                    dC[p][8] = fmaf(dz, wab, dC[p][8]);
                }
            }

        float B[NP][9];
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const float volumetric = volcoef[p] * (dC[p][0] + dC[p][4] + dC[p][8]);
#pragma unroll
            for (int r = 0; r < 3; ++r)
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    B[p][r * 3 + c] = dC[p][r * 3] * H[p][c] + dC[p][r * 3 + 1] * H[p][3 + c]
                            + dC[p][r * 3 + 2] * H[p][6 + c] + (r == c ? volumetric : 0.f);
        }

#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) {
                float m0[3], m1[3], m2[3], e0[3], e1[3], e2[3];
#pragma unroll
                for (int p = 0; p < NP; ++p) {
                    const float wab = wx[p][a] * wy[p][b], dxy = dwx[p][a] * wy[p][b],
                                xdy = wx[p][a] * dwy[p][b];
                    m0[p] = B[p][0] * dxy + B[p][1] * xdy; e0[p] = B[p][2] * wab;
                    m1[p] = B[p][3] * dxy + B[p][4] * xdy; e1[p] = B[p][5] * wab;
                    m2[p] = B[p][6] * dxy + B[p][7] * xdy; e2[p] = B[p][8] * wab;
                }
                const int row = spad(bx + a, by + b, bz);
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f;
#pragma unroll
                    for (int p = 0; p < NP; ++p) {
                        s0 = fmaf(m0[p], wz[p][c], fmaf(e0[p], dwz[p][c], s0));
                        s1 = fmaf(m1[p], wz[p][c], fmaf(e1[p], dwz[p][c], s1));
                        s2 = fmaf(m2[p], wz[p][c], fmaf(e2[p], dwz[p][c], s2));
                    }
                    const int o = row + c;
                    shared_add3(sh + o, sh + SNL + o, sh + 2 * SNL + o, s0, s1, s2);
                }
            }
    }

    __global__ __launch_bounds__(kKapplyBlock, kKapplyBlocksPerSM) void k_kapply(
        const float4* __restrict__ rec, const unsigned int* __restrict__ starts,
        const unsigned int* __restrict__ counts, const float* __restrict__ q,
        float* __restrict__ kacc, const int* __restrict__ bb, int rx, int ry, int rz, TileDims td,
        int n, TileDims active, TileDims origin, float lfac) {
        __shared__ float sh[3 * SNL];
        __shared__ float tile_q[3 * SNL];
        const int az = blockIdx.x % active.nz;
        const int ay = (blockIdx.x / active.nz) % active.ny;
        const int ax = blockIdx.x / (active.ny * active.nz);
        const int t = ((ax + origin.nx) * td.ny + ay + origin.ny) * td.nz + az + origin.nz;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];
        for (int i = threadIdx.x; i < 3 * SNL; i += blockDim.x) sh[i] = 0.0f;
        __syncthreads();

        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const long long nb = (long long)bnx * bny * bnz;
        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const int lx2 = i / (LS * LS), ly2 = (i / LS) % LS, lz2 = i % LS;
            const int gi = tx * TS - 1 + lx2, gj = ty * TS - 1 + ly2, gk = tz * TS - 1 + lz2;
            float vx = 0.f, vy = 0.f, vz = 0.f;
            if (gi >= x0 && gi < x0 + bnx && gj >= y0 && gj < y0 + bny && gk >= z0 && gk < z0 + bnz) {
                const long long o = ((long long)(gi - x0) * bny + gj - y0) * bnz + gk - z0;
                vx = q[o]; vy = q[nb + o]; vz = q[2 * nb + o];
            }
            const int si = spad(lx2, ly2, lz2);
            tile_q[si] = vx;
            tile_q[SNL + si] = vy;
            tile_q[2 * SNL + si] = vz;
        }
        __syncthreads();

        const unsigned int niter = (cnt + blockDim.x - 1) / blockDim.x;
        for (unsigned int it = 0; it < niter; it += 2) {
            float4 c0[2], c1[2];
            int bs[2] = {0, 0};
            float tv[6];
            const bool pair = (it + 1 < niter);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const unsigned int slot = (it + p) * blockDim.x + threadIdx.x;
                const unsigned int rb = st + min(slot, cnt - 1u);
                c0[p] = rec[rb];
                c1[p] = rec[(size_t)n + rb];
                unpack_pos(c0[p].x, c0[p].y, tv[3 * p + 0], tv[3 * p + 1], tv[3 * p + 2],
                           bs[p]);
            }
            const unsigned int slot0 = it * blockDim.x + threadIdx.x;
            const unsigned int slot1 = slot0 + blockDim.x;
            const bool have0 = (slot0 < cnt), have1 = (slot1 < cnt);
            const int bx = bs[0] / (TS * TS), by = (bs[0] / TS) % TS, bz = bs[0] % TS;
            if (__all_sync(0xffffffffu, (pair && have0 && have1 && bs[0] == bs[1]) ? 1 : 0)) {
                kapply_batch<2>(tile_q, sh, c0, c1, lfac, bx, by, bz, tv);
            } else {
                if (have0) kapply_batch<1>(tile_q, sh, c0, c1, lfac, bx, by, bz, tv);
                if (have1) {
                    const int b1x = bs[1] / (TS * TS), b1y = (bs[1] / TS) % TS, b1z = bs[1] % TS;
                    kapply_batch<1>(tile_q, sh, c0 + 1, c1 + 1, lfac, b1x, b1y, b1z, tv + 3);
                }
            }
        }
        __syncthreads();

        const int cx0 = tx * TS - 1, cy0 = ty * TS - 1, cz0 = tz * TS - 1;
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const int lz2 = i % LS, ly2 = (i / LS) % LS, lx2 = i / (LS * LS);
            const int si = spad(lx2, ly2, lz2);
            const float a0 = sh[si], a1 = sh[SNL + si], a2 = sh[2 * SNL + si];
            if (a0 == 0.0f && a1 == 0.0f && a2 == 0.0f) continue;
            const int gi = cx0 + lx2, gj = cy0 + ly2, gk = cz0 + lz2;
            if (gi < 0 || gi >= rx || gj < 0 || gj >= ry || gk < 0 || gk >= rz) continue;
            const long long o = (((long long)(gi - x0) * bny) + (gj - y0)) * bnz + (gk - z0);
            atomicAdd(kacc + o, a0);
            atomicAdd(kacc + nb + o, a1);
            atomicAdd(kacc + 2 * nb + o, a2);
        }
    }

    __global__ void k_pack_v4(const float* __restrict__ v, const int* __restrict__ bb, int rx,
                              int ry, int rz, float4* __restrict__ out) {
        const long long nb = box_cells(bb, rx, ry, rz);
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nb; i += stride)
            out[i] = make_float4(v[i], v[nb + i], v[2 * nb + i], 0.f);
    }

    __global__ void k_export_v(const float* __restrict__ v, const int* __restrict__ bb, int rx,
                               int ry, int rz, long long cells, float* __restrict__ ox,
                               float* __restrict__ oy, float* __restrict__ oz) {
        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const long long nb = (long long)bnx * bny * bnz;
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += stride) {
            const int gk = (int)(c % rz), gj = (int)((c / rz) % ry), gi = (int)(c / ((long long)rz * ry));
            float ux = 0.f, uy = 0.f, uz = 0.f;
            if (gi >= x0 && gi < x0 + bnx && gj >= y0 && gj < y0 + bny && gk >= z0
                && gk < z0 + bnz) {
                const long long o = (((long long)(gi - x0) * bny) + (gj - y0)) * bnz + (gk - z0);
                ux = v[o]; uy = v[nb + o]; uz = v[2 * nb + o];
            }
            ox[c] = ux; oy[c] = uy; oz[c] = uz;
        }
    }

    // Stage 3. A particle per group of four lanes (a quad). Lanes 0-2 of the
    // quad load float4 cells 0-2 of each of the particle's nine z-columns of
    // the float4 velocity grid, so a column is one coalesced request instead of
    // three, and park them in shared memory; each lane then sums the columns
    // (q, q+4, q+8) it owns, the quad adds up its partial sums with shuffles, and lanes 0-2 write one
    // row of the new F each and lane 3 the new position and velocity.
    template <typename Index>
    __global__ __launch_bounds__(kGatherBlock) void k_g2p(
        const float *__restrict__ par_p, const float *__restrict__ par_F,
        const float4 *__restrict__ v, const int *__restrict__ bb, int rx, int ry, int rz,
        int n, float inv_ds, float dt, float *__restrict__ o_p, float *__restrict__ o_u,
        float *__restrict__ o_F)
    {
        __shared__ float4 win[kGatherBlock / 4][9][3];
        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const int q = threadIdx.x & 3;
        float4 (*mine)[3] = win[threadIdx.x >> 2];
        const Index nquads = (Index)gridDim.x * (blockDim.x >> 2);
        const Index rowstride = (Index)bny * bnz;
        const Index first = (Index)blockIdx.x * (blockDim.x >> 2) + (threadIdx.x >> 2);
        // every lane of a warp runs the same number of iterations (for the shuffles)
        const Index warp_first = first - ((threadIdx.x & 31) >> 2);
        for (Index wi = warp_first; wi < n; wi += nquads)
        {
            const Index i = wi + ((threadIdx.x & 31) >> 2);
            const bool live = i < n;
            const Index ii = live ? i : (Index)(n - 1);
            const float px = __ldg(par_p + ii);
            const float py = __ldg(par_p + n + ii);
            const float pz = __ldg(par_p + 2 * (Index)n + ii);

            const float gx = grid_coord(px, inv_ds);
            const float gy = grid_coord(py, inv_ds);
            const float gz = grid_coord(pz, inv_ds);
            const int bx = (int)floorf(gx - 1.0f);
            const int by = (int)floorf(gy - 1.0f);
            const int bz = (int)floorf(gz - 1.0f);
            const Index base = ((Index)(bx - x0) * bny + (by - y0)) * bnz + (bz - z0);

            if (q < 3)
            {
#pragma unroll
                for (int col = 0; col < 9; ++col)
                {
                    const Index offset = base + (col / 3) * rowstride + (Index)(col % 3) * bnz;
                    mine[col][q] = __ldg(v + offset + q);
                }
            }
            __syncwarp();

            float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
            bspline(gx - (float)bx - 0.5f, wx, dwx);
            bspline(gy - (float)by - 0.5f, wy, dwy);
            bspline(gz - (float)bz - 0.5f, wz, dwz);

            float v0 = 0.f, v1 = 0.f, v2 = 0.f;
            float G[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int cc = 0; cc < 3; ++cc)
            {
                const int col = q + 4 * cc;
                if (col >= 9) break;
                const int a = col / 3, b = col % 3;
                float3 st[3];
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    st[c] = make_float3(mine[col][c].x, mine[col][c].y, mine[col][c].z);
                float ax = 0.f, ay = 0.f, az = 0.f, dx = 0.f, dy = 0.f, dz = 0.f;
#pragma unroll
                for (int c = 0; c < 3; ++c)
                {
                    const float3 u = st[c];
                    const float w = wz[c];
                    const float d = dwz[c];
                    ax = fmaf(w, u.x, ax);
                    ay = fmaf(w, u.y, ay);
                    az = fmaf(w, u.z, az);
                    dx = fmaf(d, u.x, dx);
                    dy = fmaf(d, u.y, dy);
                    dz = fmaf(d, u.z, dz);
                }
                const float wab = wx[a] * wy[b];
                const float dxy = dwx[a] * wy[b];
                const float xdy = wx[a] * dwy[b];
                v0 = fmaf(wab, ax, v0);
                v1 = fmaf(wab, ay, v1);
                v2 = fmaf(wab, az, v2);
                G[0] = fmaf(ax, dxy, G[0]); G[1] = fmaf(ax, xdy, G[1]); G[2] = fmaf(dx, wab, G[2]);
                G[3] = fmaf(ay, dxy, G[3]); G[4] = fmaf(ay, xdy, G[4]); G[5] = fmaf(dy, wab, G[5]);
                G[6] = fmaf(az, dxy, G[6]); G[7] = fmaf(az, xdy, G[7]); G[8] = fmaf(dz, wab, G[8]);
            }
            __syncwarp();
#pragma unroll
            for (int o = 1; o <= 2; o <<= 1)
            {
                v0 += __shfl_xor_sync(0xffffffffu, v0, o);
                v1 += __shfl_xor_sync(0xffffffffu, v1, o);
                v2 += __shfl_xor_sync(0xffffffffu, v2, o);
#pragma unroll
                for (int e = 0; e < 9; ++e) G[e] += __shfl_xor_sync(0xffffffffu, G[e], o);
            }
            if (!live) continue;

            // F_new = F + (dt G) F, with G still in grid units (hence inv_ds);
            // lane a of the quad writes row a of F_new, lane 3 the rest
            const float sc = dt * inv_ds;
            if (q < 3)
            {
                const int a = q;
                float F[9];
#pragma unroll
                for (int e = 0; e < 9; ++e) F[e] = __ldcs(par_F + ((Index)e * n + i));
                const float ga0 = a == 0 ? G[0] : (a == 1 ? G[3] : G[6]);
                const float ga1 = a == 0 ? G[1] : (a == 1 ? G[4] : G[7]);
                const float ga2 = a == 0 ? G[2] : (a == 1 ? G[5] : G[8]);
                const float g0 = sc * ga0, g1 = sc * ga1, g2 = sc * ga2;
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
                    const float fab = a == 0 ? F[b] : (a == 1 ? F[3 + b] : F[6 + b]);
                    __stcs(o_F + ((Index)(a * 3 + b) * n + i),
                           fab + g0 * F[0 * 3 + b] + g1 * F[1 * 3 + b] + g2 * F[2 * 3 + b]);
                }
            }
            else
            {
                __stcs(o_u + i, v0);
                __stcs(o_u + (n + i), v1);
                __stcs(o_u + (2 * (Index)n + i), v2);
                __stcs(o_p + i, px + dt * v0);
                __stcs(o_p + (n + i), py + dt * v1);
                __stcs(o_p + (2 * (Index)n + i), pz + dt * v2);
            }
        }
    }

    class MpmSemiImplicit
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_u,
                   py::array_t<float, py::array::c_style> par_F,
                   int res_x,
                   int res_y,
                   int res_z,
                   float len_y,
                   float dt,
                   float mu,
                   float la,
                   float p_mass,
                   float p_vol,
                   float tol)
        {
            auto bp = par_p.request(), bu = par_u.request(), bF = par_F.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != bp.shape[1])
                throw std::runtime_error("par_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != bp.shape[1])
                throw std::runtime_error("par_F must have shape (9, num_particles)");
            if (res_x <= 0 || res_y <= 0 || res_z <= 0)
                throw std::runtime_error("resolution must be positive");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            if (!(tol > 0.0f))
                throw std::runtime_error("tol must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = res_x;
            res_y_ = res_y;
            res_z_ = res_z;
            num_cells_ = static_cast<size_t>(res_x) * res_y * res_z;
            len_y_ = len_y;
            dt_ = dt;
            mu_ = mu;
            la_ = la;
            p_mass_ = p_mass;
            p_vol_ = p_vol;
            tol_ = tol;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, 3 * pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_o_p_, 3 * pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, 3 * pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_F_, 9 * pbytes), "cudaMalloc o_F");
            ck(cudaMalloc(&d_o_ux_, gbytes), "cudaMalloc o_ux");
            ck(cudaMalloc(&d_o_uy_, gbytes), "cudaMalloc o_uy");
            ck(cudaMalloc(&d_o_uz_, gbytes), "cudaMalloc o_uz");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_u_, bu.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_u");
            ck(cudaMemcpy(d_par_F_, bF.ptr, 9 * pbytes, cudaMemcpyHostToDevice), "H2D par_F");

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
        // arrays -- positions o_p (3, num_particles), velocities o_u
        // (3, num_particles), deformation gradients o_F (9, num_particles) --
        // and the solved grid velocity o_ux, o_uy, o_uz, each
        // (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_F,
                    py::array_t<float, py::array::c_style> o_ux,
                    py::array_t<float, py::array::c_style> o_uy,
                    py::array_t<float, py::array::c_style> o_uz)
        {
            auto bp = o_p.request(), bu = o_u.request(), bF = o_F.request();
            auto bx = o_ux.request(), by = o_uy.request(), bz = o_uz.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != num_particles_)
                throw std::runtime_error("o_F must have shape (9, num_particles)");
            auto grid = [&](const py::buffer_info &b)
            {
                return b.ndim == 3 && b.shape[0] == res_x_ && b.shape[1] == res_y_ &&
                       b.shape[2] == res_z_;
            };
            if (!grid(bx))
                throw std::runtime_error("o_ux must have shape (res_x, res_y, res_z)");
            if (!grid(by))
                throw std::runtime_error("o_uy must have shape (res_x, res_y, res_z)");
            if (!grid(bz))
                throw std::runtime_error("o_uz must have shape (res_x, res_y, res_z)");
            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bF.ptr, d_o_F_, 9 * pbytes, cudaMemcpyDeviceToHost), "D2H o_F");
            ck(cudaMemcpy(bx.ptr, d_o_ux_, gbytes, cudaMemcpyDeviceToHost), "D2H o_ux");
            ck(cudaMemcpy(by.ptr, d_o_uy_, gbytes, cudaMemcpyDeviceToHost), "D2H o_uy");
            ck(cudaMemcpy(bz.ptr, d_o_uz_, gbytes, cudaMemcpyDeviceToHost), "D2H o_uz");
        }

        ~MpmSemiImplicit()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_F_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_F_);
            cudaFree(d_o_ux_);
            cudaFree(d_o_uy_);
            cudaFree(d_o_uz_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x * res_y * res_z
        float len_y_ = 0.0f, dt_ = 0.0f, mu_ = 0.0f, la_ = 0.0f;
        float p_mass_ = 0.0f, p_vol_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as par_p, par_u and par_F:
        // float32, (3, num_particles), (3, num_particles) and
        // (9, num_particles), row-major. compute() may overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_u_ = nullptr;
        float *d_par_F_ = nullptr;

        // Output device buffers, laid out exactly as o_p, o_u and o_F:
        // float32, (3, num_particles), (3, num_particles) and
        // (9, num_particles), row-major. compute() writes the result here.
        float *d_o_p_ = nullptr;
        float *d_o_u_ = nullptr;
        float *d_o_F_ = nullptr;

        // Output device buffers, laid out exactly as o_ux, o_uy and o_uz:
        // float32, (res_x, res_y, res_z), row-major. compute() writes the
        // solved grid velocity here.
        float *d_o_ux_ = nullptr;
        float *d_o_uy_ = nullptr;
        float *d_o_uz_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            inv_ds_ = (float)res_y_ / len_y_;
            td_.nx = (res_x_ + TS - 1) / TS;
            td_.ny = (res_y_ + TS - 1) / TS;
            td_.nz = (res_z_ + TS - 1) / TS;
            num_tiles_ = td_.nx * td_.ny * td_.nz;

            ck(cudaMalloc(&d_counts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc counts");
            ck(cudaMalloc(&d_starts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc starts");
            ck(cudaMalloc(&d_cursor_, sizeof(unsigned int) * num_tiles_), "cudaMalloc cursor");
            ck(cudaMalloc(&d_bb_, sizeof(int) * 6), "cudaMalloc bb");
            ck(cudaMalloc(&d_scal_, sizeof(float) * 8), "cudaMalloc scal");
            ck(cudaMalloc(&d_part_, sizeof(float) * kDotBlocks), "cudaMalloc part");
            ck(cudaMalloc(&d_part2_, sizeof(float) * kDotBlocks), "cudaMalloc part2");
            ck(cudaMallocHost(&h_scal_, sizeof(float) * 8), "cudaMallocHost scal");
            ck(cudaMallocHost(&h_bb_, sizeof(int) * 6), "cudaMallocHost bb");
            // a size query only: with a null buffer cub launches nothing
            ck(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, d_counts_, d_starts_, num_tiles_),
               "scan size");
            ck(cudaMalloc(&d_scan_tmp_, scan_bytes_), "cudaMalloc scan");
            if (num_particles_ <= 0)
                return;

            const size_t n = (size_t)num_particles_, cells = num_cells_;
            ck(cudaMalloc(&d_aos_, sizeof(float) * 16 * n), "cudaMalloc aos");
            ck(cudaMalloc(&d_order_, sizeof(int) * n), "cudaMalloc order");
            ck(cudaMalloc(&d_order2_, sizeof(int) * n), "cudaMalloc order2");
            ck(cudaMalloc(&d_rec_, sizeof(float) * kCgRecFloats * n), "cudaMalloc rec");
            ck(cudaMalloc(&d_mass_, sizeof(float) * cells), "cudaMalloc mass");
            ck(cudaMalloc(&d_kacc_, sizeof(float) * 4 * cells), "cudaMalloc kacc");
            ck(cudaMalloc(&d_v_, sizeof(float) * 3 * cells), "cudaMalloc v");
            ck(cudaMalloc(&d_v0_, sizeof(float) * 3 * cells), "cudaMalloc v0");
            ck(cudaMalloc(&d_s_, sizeof(float) * 3 * cells), "cudaMalloc s");
            ck(cudaMalloc(&d_q_, sizeof(float) * 3 * cells), "cudaMalloc q");
            ck(cudaMalloc(&d_ap_, sizeof(float) * 3 * cells), "cudaMalloc ap");
            ck(cudaMalloc(&d_diag_, sizeof(float) * 3 * cells), "cudaMalloc diag");
            ck(cudaMalloc(&d_invp_, sizeof(float) * 3 * cells), "cudaMalloc invp");
        }

        void compute()
        {
            const int n = num_particles_, rx = res_x_, ry = res_y_, rz = res_z_;
            if (n <= 0)
            {
                ck(cudaMemsetAsync(d_o_ux_, 0, sizeof(float) * num_cells_), "memset o_ux");
                ck(cudaMemsetAsync(d_o_uy_, 0, sizeof(float) * num_cells_), "memset o_uy");
                ck(cudaMemsetAsync(d_o_uz_, 0, sizeof(float) * num_cells_), "memset o_uz");
                return;
            }

            // --- sort the particles by tile, and by stencil base cell inside a tile
            const int pgrid = (n + kSortBlock - 1) / kSortBlock;
            k_pack_aos<<<pgrid, kSortBlock>>>(d_par_p_, d_par_u_, d_par_F_, n, d_aos_);
            ck(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * num_tiles_), "memset counts");
            k_box_init<<<1, 1>>>(d_bb_, rx, ry, rz);
            k_tile_histogram<<<pgrid, kSortBlock>>>(d_par_p_, n, inv_ds_, rx, ry, rz, td_, d_counts_,
                                                    d_bb_);
            ck(cub::DeviceScan::ExclusiveSum(d_scan_tmp_, scan_bytes_, d_counts_, d_starts_,
                                             num_tiles_), "scan");
            ck(cudaMemcpyAsync(d_cursor_, d_starts_, sizeof(unsigned int) * num_tiles_,
                               cudaMemcpyDeviceToDevice), "copy cursor");
            // the base-cell reorder packs the cell into the index's top 6 bits
            const bool reorder = (n < (1 << 26));
            k_bucket_idx<<<pgrid, kSortBlock>>>(d_par_p_, n, inv_ds_, rx, ry, rz, td_, d_cursor_,
                                                d_order_, reorder);
            const int *order = reorder ? d_order2_ : d_order_;
            if (reorder)
                k_cell_reorder<<<num_tiles_, kReorderBlock>>>(n, d_starts_, d_counts_, d_order_,
                                                              d_order2_);

            // --- stage 1 and the solve's right-hand side and preconditioner
            const int ggrid = kDotBlocks;
            const float dscale = p_vol_ * inv_ds_ * inv_ds_;
            const float lfac = la_ / (8.0f * mu_ * mu_ * mu_ * dscale * dscale);

            k_clear_planes<<<ggrid, kGridBlock>>>(d_kacc_, 4, d_bb_, rx, ry, rz);
            k_clear_planes<<<ggrid, kGridBlock>>>(d_diag_, 3, d_bb_, rx, ry, rz);
            k_p2g_inertia<<<num_tiles_, kTileBlock>>>(d_aos_, order, d_starts_, d_counts_, d_kacc_,
                                                      d_bb_, rx, ry, rz, td_, inv_ds_, p_mass_);
            k_init_v<<<ggrid, kGridBlock>>>(d_kacc_, d_bb_, rx, ry, rz, d_mass_, d_v0_);
            k_prepare<<<num_tiles_, kTileBlock>>>(d_aos_, order, d_starts_, d_counts_, d_kacc_,
                                                  d_diag_, d_rec_, d_bb_, rx, ry, rz, td_, inv_ds_,
                                                  mu_, la_, p_vol_, n);
            k_rhs_init<<<ggrid, kGridBlock>>>(d_v_, d_v0_, d_kacc_, d_mass_, d_bb_, rx, ry, rz, dt_,
                                              d_diag_, d_invp_, d_s_, d_q_, d_part_, d_part2_);
            k_dot_final<<<1, 256>>>(d_part_, ggrid, d_scal_, 0);
            k_dot_final<<<1, 256>>>(d_part2_, ggrid, d_scal_, 3);
            ck(cudaMemcpyAsync(h_scal_ + 3, d_scal_ + 3, sizeof(float), cudaMemcpyDeviceToHost),
               "D2H |b|^2");
            ck(cudaMemcpyAsync(h_bb_, d_bb_, sizeof(int) * 6, cudaMemcpyDeviceToHost), "D2H bb");
            ck(cudaStreamSynchronize(0), "sync");
            const float target = tol_ * sqrtf(fmaxf(h_scal_[3], 0.0f));
            const TileDims origin = {h_bb_[0] / TS, h_bb_[1] / TS, h_bb_[2] / TS};
            const TileDims active = {h_bb_[3] / TS - origin.nx + 1, h_bb_[4] / TS - origin.ny + 1,
                                     h_bb_[5] / TS - origin.nz + 1};
            const int active_tiles = active.nx * active.ny * active.nz;

            // --- stage 2: Jacobi-preconditioned CG, stopped on the recursive
            // residual (scal: 0 = r.z, 1 = q.Aq, 2 = new r.z, 3 = |b|^2,
            // 4 = breakdown flag, 5 = |r|^2)
            k_clear_flag<<<1, 1>>>(d_scal_);
            for (int k = 0; k < kCgMax; ++k)
            {
                k_kapply<<<active_tiles, kKapplyBlock>>>(d_rec_, d_starts_, d_counts_, d_q_, d_kacc_,
                                                         d_bb_, rx, ry, rz, td_, n, active, origin,
                                                         lfac);
                k_ap_finish<<<ggrid, kGridBlock>>>(d_q_, d_kacc_, d_mass_, d_bb_, rx, ry, rz,
                                                   dt_ * dt_, d_ap_, d_part_);
                k_dot_final<<<1, 256>>>(d_part_, ggrid, d_scal_, 1);
                k_cg_update<<<ggrid, kGridBlock>>>(d_v_, d_s_, d_q_, d_ap_, d_invp_, d_bb_, rx, ry,
                                                   rz, d_scal_, d_part_, d_part2_);
                k_dot_final<<<1, 256>>>(d_part_, ggrid, d_scal_, 2);
                k_dot_final<<<1, 256>>>(d_part2_, ggrid, d_scal_, 5);
                k_cg_dir<<<ggrid, kGridBlock>>>(d_q_, d_s_, d_invp_, d_bb_, rx, ry, rz, d_scal_);
                k_cg_advance<<<1, 1>>>(d_scal_);
                ck(cudaMemcpyAsync(h_scal_ + 4, d_scal_ + 4, sizeof(float) * 2,
                                   cudaMemcpyDeviceToHost), "D2H residual");
                ck(cudaStreamSynchronize(0), "sync");
                if (h_scal_[4] > 0.0f) break;
                if (sqrtf(fmaxf(h_scal_[5], 0.0f)) <= target) break;
            }

            // --- stage 3 and the grid velocity output
            k_pack_v4<<<ggrid, kGridBlock>>>(d_v_, d_bb_, rx, ry, rz, reinterpret_cast<float4 *>(d_kacc_));
            // four lanes per particle; the kernel strides over any remainder
            const int g2p_grid = (int)std::min<long long>(((long long)n * 4 - 1) / kGatherBlock + 1, 1 << 20);
            if (num_cells_ <= INT_MAX / 4 && n <= INT_MAX / 9)
                k_g2p<int><<<g2p_grid, kGatherBlock>>>(d_par_p_, d_par_F_,
                                                       reinterpret_cast<const float4 *>(d_kacc_), d_bb_,
                                                       rx, ry, rz, n, inv_ds_, dt_, d_o_p_, d_o_u_, d_o_F_);
            else
                k_g2p<long long><<<g2p_grid, kGatherBlock>>>(d_par_p_, d_par_F_,
                                                             reinterpret_cast<const float4 *>(d_kacc_),
                                                             d_bb_, rx, ry, rz, n, inv_ds_, dt_, d_o_p_,
                                                             d_o_u_, d_o_F_);
            k_export_v<<<ggrid, kGridBlock>>>(d_v_, d_bb_, rx, ry, rz, (long long)num_cells_, d_o_ux_,
                                              d_o_uy_, d_o_uz_);
        }

        void release()
        {
            for (void *p : {(void *)d_aos_, (void *)d_order_, (void *)d_order2_, (void *)d_rec_,
                            (void *)d_mass_, (void *)d_kacc_, (void *)d_v_, (void *)d_v0_,
                            (void *)d_s_, (void *)d_q_, (void *)d_ap_, (void *)d_counts_,
                            (void *)d_starts_, (void *)d_cursor_, (void *)d_bb_, (void *)d_scal_,
                            (void *)d_part_, (void *)d_part2_, (void *)d_diag_, (void *)d_invp_,
                            d_scan_tmp_})
                cudaFree(p);
            if (h_scal_) cudaFreeHost(h_scal_);
            if (h_bb_) cudaFreeHost(h_bb_);
        }

        float inv_ds_ = 0.f;
        TileDims td_ = {0, 0, 0};
        int num_tiles_ = 0;

        float4 *d_aos_ = nullptr;
        int *d_order_ = nullptr;
        int *d_order2_ = nullptr;
        float4 *d_rec_ = nullptr;
        float *d_mass_ = nullptr;
        float *d_kacc_ = nullptr, *d_v_ = nullptr, *d_v0_ = nullptr;
        float *d_s_ = nullptr, *d_q_ = nullptr, *d_ap_ = nullptr;
        float *d_diag_ = nullptr, *d_invp_ = nullptr;
        unsigned int *d_counts_ = nullptr, *d_starts_ = nullptr, *d_cursor_ = nullptr;
        int *d_bb_ = nullptr;
        float *d_scal_ = nullptr, *d_part_ = nullptr, *d_part2_ = nullptr;
        float *h_scal_ = nullptr;
        int *h_bb_ = nullptr;
        void *d_scan_tmp_ = nullptr;
        size_t scan_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(mpm_semi_implicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one semi-implicit (linearised backward Euler) MPM time step";

    py::class_<ref_impl::MpmSemiImplicit>(m, "MpmSemiImplicit")
        .def(py::init<>())
        .def("input", &ref_impl::MpmSemiImplicit::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_F"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("mu"), py::arg("la"),
             py::arg("p_mass"), py::arg("p_vol"), py::arg("tol"),
             "Input the particle positions par_p, velocities par_u and "
             "deformation gradients par_F, set the cell resolution, len_y (ds "
             "= len_y / res_y), the timestep dt, the Lame parameters mu and "
             "la, the particle mass p_mass and rest volume p_vol, and tol, the"
             " relative residual the solve must reach, copy the arrays to the "
             "device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::MpmSemiImplicit::exec,
             "Run one semi-implicit MPM time step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::MpmSemiImplicit::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_F"),
             py::arg("o_ux"), py::arg("o_uy"), py::arg("o_uz"),
             "Output the updated particle positions, velocities and "
             "deformation gradients, and the solved grid velocity, back into "
             "numpy arrays.");
}
