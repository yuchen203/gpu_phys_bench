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

    // Advances a set of MPM particles by one explicit time step: the
    // particles scatter mass, momentum and elastic force onto a cell-centered
    // grid with a quadratic B-spline kernel, the grid is converted to
    // velocity, and each particle gathers back a new velocity and velocity
    // gradient with which its deformation gradient and position are advanced.
    // The kernel, its derivative, the constitutive model and the update
    // formulas are specified in the task description; this block only pins
    // the array formats. The grid is internal to the step -- it is neither
    // input nor output, and nothing here constrains how it is stored.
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
    // (la stands for lambda, which C++ reserves), the particle mass p_mass and
    // the particle rest volume p_vol. Dividing a position by ds = len_y /
    // res_y puts it in grid units, from which the base cell of a particle's
    // 3x3x3 stencil is floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // The particle state after the step, in the same particle order as the
    // input: the new positions (3, num_particles), the new velocities
    // (3, num_particles), and the new deformation gradients
    // (9, num_particles) in the same row 3*a + b layout. Nothing is written
    // to disk: the caller supplies the destination arrays and output() fills
    // them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // One explicit MPM step. Particles are counting-sorted into tiles of 4x4x4
    // cells (by the cell holding the particle) while the particle cells' bounding
    // box is reduced; the grid is kept only over that box grown by one cell, as
    // float3 momentum (then velocity) plus a mass array. One block per tile
    // scatters into a shared-memory copy of the tile plus a one-cell halo and
    // adds it to the box grid; the grid is converted to velocity, and the gather
    // gives each particle four lanes (see k_g2p).
    constexpr int TS = 4;
    constexpr int LS = TS + 2;
    constexpr int NL = LS * LS * LS;
    constexpr int PZ = 12;
    constexpr int SN = LS * LS * PZ;
    constexpr int kSortBlock = 256;
    constexpr int kScatterBlock = 128;
    constexpr int kGatherBlock = 256;

    struct TileDims
    {
        int nx, ny, nz;
    };

    __device__ __forceinline__ float grid_coord(float p, float inv_ds)
    {
        return __fmul_rn(p, inv_ds);
    }

    __device__ __forceinline__ int tile_of(float gx, float gy, float gz, int rx, int ry, int rz,
                                           TileDims td)
    {
        const int i = min(max((int)floorf(gx), 0), rx - 1) / TS;
        const int j = min(max((int)floorf(gy), 0), ry - 1) / TS;
        const int k = min(max((int)floorf(gz), 0), rz - 1) / TS;
        return (i * td.ny + j) * td.nz + k;
    }

    // The grid box: the particle cells' bounding box bb grown by one cell per
    // side and clamped to the grid.
    __device__ __forceinline__ void box_of(const int *__restrict__ bb, int rx, int ry, int rz,
                                           int &x0, int &y0, int &z0, int &nx, int &ny, int &nz)
    {
        const int res[3] = {rx, ry, rz};
        int lo[3], hi[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            lo[c] = max(bb[c] - 1, 0);
            hi[c] = min(bb[3 + c] + 1, res[c] - 1);
            if (hi[c] < lo[c]) { lo[c] = 0; hi[c] = res[c] - 1; }
        }
        x0 = lo[0]; y0 = lo[1]; z0 = lo[2];
        nx = hi[0] - lo[0] + 1; ny = hi[1] - lo[1] + 1; nz = hi[2] - lo[2] + 1;
    }

    __device__ __forceinline__ float det3(const float m[9])
    {
        return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
             + m[2] * (m[3] * m[7] - m[4] * m[6]);
    }

    __device__ __forceinline__ void inv3(const float m[9], float out[9])
    {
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

    // Tile histogram, fused with the reduction of the particle cells' bounding box.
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
            for (int w = 0; w < kSortBlock / 32; ++w) {
                l = min(l, slo[c][w]);
                h = max(h, shi[c][w]);
            }
            atomicMin(&bb[c], l);
            atomicMax(&bb[3 + c], h);
        }
    }

    // Per-particle stress term: B = b_scale * P(F) F^T for the fixed corotated
    // model (P = 2 mu (F - R) + la (J - 1) J F^-T). P F^T is symmetric, so only
    // its upper triangle {00, 01, 02, 11, 12, 22} is returned.
    __device__ __forceinline__ void stress_b(const float F[9], float mu, float la, float b_scale,
                                             float Bs[6])
    {
        float R[9], FI[9];
        polar3(F, R);
        inv3(F, FI);
        const float J = det3(F);
        const float cj = la * (J - 1.0f) * J;
        float P[9];
#pragma unroll
        for (int r = 0; r < 3; ++r)
#pragma unroll
            for (int c = 0; c < 3; ++c)
                P[r * 3 + c] = 2.0f * mu * (F[r * 3 + c] - R[r * 3 + c]) + cj * FI[c * 3 + r];
        const int rr[6] = {0, 0, 0, 1, 1, 2}, cc[6] = {0, 1, 2, 1, 2, 2};
#pragma unroll
        for (int e = 0; e < 6; ++e)
        {
            const int r = rr[e], c = cc[e];
            Bs[e] = b_scale
                  * (P[r * 3 + 0] * F[c * 3 + 0] + P[r * 3 + 1] * F[c * 3 + 1]
                     + P[r * 3 + 2] * F[c * 3 + 2]);
        }
    }

    // Counting-sort scatter by tile, fused with the per-particle work: reads the
    // SoA input rows coalesced, evaluates the stress term, and writes one 48-byte
    // record {x, y, z, m v_x | m v_y, m v_z, B00, B01 | B02, B11, B12, B22} at the
    // particle's sorted slot, so k_scatter streams its tile's particles in order.
    __global__ void k_bucket_pack(const float *__restrict__ par_p, const float *__restrict__ par_u,
                                  const float *__restrict__ par_F, int n, float inv_ds, int rx,
                                  int ry, int rz, TileDims td, float p_mass, float b_scale,
                                  float mu, float la, unsigned int *__restrict__ cursor,
                                  float4 *__restrict__ aos)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        const float px = par_p[i], py = par_p[i + n], pz = par_p[i + 2 * n];
        const int t = tile_of(grid_coord(px, inv_ds), grid_coord(py, inv_ds),
                              grid_coord(pz, inv_ds), rx, ry, rz, td);
        float F[9];
#pragma unroll
        for (int r = 0; r < 9; ++r) F[r] = par_F[(size_t)r * n + i];
        const float ux = par_u[i], uy = par_u[i + n], uz = par_u[i + 2 * n];
        float Bs[6];
        stress_b(F, mu, la, b_scale, Bs);
        const unsigned int s = atomicAdd(&cursor[t], 1u);
        float4 *d = aos + (size_t)s * 3;
        d[0] = make_float4(px, py, pz, p_mass * ux);
        d[1] = make_float4(p_mass * uy, p_mass * uz, Bs[0], Bs[1]);
        d[2] = make_float4(Bs[2], Bs[3], Bs[4], Bs[5]);
    }

    // Quadratic B-spline weights and derivatives (grid units) of the three
    // stencil cells, t being the particle's offset from the base cell's centre.
    __device__ __forceinline__ void bspline(float t, float w[3], float dw[3])
    {
        w[0] = 0.5f * (1.5f - t) * (1.5f - t);
        w[1] = 0.75f - (t - 1.0f) * (t - 1.0f);
        w[2] = 0.5f * (t - 0.5f) * (t - 0.5f);
        dw[0] = t - 1.5f;
        dw[1] = -2.0f * (t - 1.0f);
        dw[2] = t - 0.5f;
    }

    __global__ void k_box_init(int* __restrict__ bb, int rx, int ry, int rz) {
        bb[0] = rx; bb[1] = ry; bb[2] = rz;
        bb[3] = -1; bb[4] = -1; bb[5] = -1;
    }

    __global__ void k_clear_box(const int* __restrict__ bb, int rx, int ry, int rz,
                                float3* __restrict__ g, float* __restrict__ mass) {
        int x0, y0, z0, nx, ny, nz;
        box_of(bb, rx, ry, rz, x0, y0, z0, nx, ny, nz);
        const long long total = (long long)nx * ny * nz;
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < total; q += stride) {
            g[q] = make_float3(0.f, 0.f, 0.f);
            mass[q] = 0.f;
        }
        if (blockIdx.x == 0 && threadIdx.x < 3)
            reinterpret_cast<float*>(g)[3 * total + threadIdx.x] = 0.f;
    }

    // One block per tile: accumulates mass and momentum + dt * force of the
    // tile's particles in shared memory, then adds them to the box grid.
    __global__ __launch_bounds__(kScatterBlock, 10) void k_scatter(
        const float4* __restrict__ aos, const unsigned int* __restrict__ starts,
        const unsigned int* __restrict__ counts, float3* __restrict__ g, float* __restrict__ mass,
        const int* __restrict__ bb, int rx, int ry, int rz, TileDims td, float inv_ds,
        float p_mass) {
        __shared__ float sh[4 * SN];

        const int t = blockIdx.x;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];

        for (int i = threadIdx.x; i < 4 * SN; i += blockDim.x) sh[i] = 0.f;
        __syncthreads();

        const int tz = t % td.nz;
        const int ty = (t / td.nz) % td.ny;
        const int tx = t / (td.nz * td.ny);
        const float ox = (float)(tx * TS - 1);
        const float oy = (float)(ty * TS - 1);
        const float oz = (float)(tz * TS - 1);

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x) {
            const long long a3 = (long long)(st + p) * 3;
            const float4 q0 = aos[a3];
            const float4 q1 = aos[a3 + 1];
            const float4 q2 = aos[a3 + 2];

            const float B[9] = {q1.z, q1.w, q2.x, q1.w, q2.y, q2.z, q2.x, q2.z, q2.w};
            const float A[3] = {q0.w, q1.x, q1.y};

            const float lx = grid_coord(q0.x, inv_ds) - ox, ly = grid_coord(q0.y, inv_ds) - oy,
                        lz = grid_coord(q0.z, inv_ds) - oz;
            const int bx = min(max((int)floorf(lx - 1.0f), 0), TS - 1);
            const int by = min(max((int)floorf(ly - 1.0f), 0), TS - 1);
            const int bz = min(max((int)floorf(lz - 1.0f), 0), TS - 1);
            const float txf = lx - (float)bx - 0.5f;
            const float tyf = ly - (float)by - 0.5f;
            const float tzf = lz - (float)bz - 0.5f;

            float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
            bspline(txf, wx, dwx);
            bspline(tyf, wy, dwy);
            bspline(tzf, wz, dwz);

#pragma unroll
            for (int a = 0; a < 3; ++a) {
#pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const float wab = wx[a] * wy[b];
                    const float dxy = dwx[a] * wy[b];
                    const float xdy = wx[a] * dwy[b];
                    const float pmw = p_mass * wab;
                    const float m0 = wab * A[0] - (B[0] * dxy + B[1] * xdy);
                    const float m1 = wab * A[1] - (B[3] * dxy + B[4] * xdy);
                    const float m2 = wab * A[2] - (B[6] * dxy + B[7] * xdy);
                    const float e0 = B[2] * wab;
                    const float e1 = B[5] * wab;
                    const float e2 = B[8] * wab;
                    const int row = ((bx + a) * LS + (by + b)) * PZ + bz;
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const float wzc = wz[c];
                        const float dwzc = dwz[c];
                        const int o = row + c;
                        atomicAdd(sh + o, pmw * wzc);
                        atomicAdd(sh + SN + o, m0 * wzc - e0 * dwzc);
                        atomicAdd(sh + 2 * SN + o, m1 * wzc - e1 * dwzc);
                        atomicAdd(sh + 3 * SN + o, m2 * wzc - e2 * dwzc);
                    }
                }
            }
        }
        __syncthreads();

        int x0, y0, z0, bnx, bny, bnz;
        box_of(bb, rx, ry, rz, x0, y0, z0, bnx, bny, bnz);
        const int cx0 = tx * TS - 1, cy0 = ty * TS - 1, cz0 = tz * TS - 1;
        for (int i = threadIdx.x; i < NL; i += blockDim.x) {
            const int si = (i / LS) * PZ + i % LS;
            const float m = sh[si];
            const float q0 = sh[SN + si];
            const float q1 = sh[2 * SN + si];
            const float q2 = sh[3 * SN + si];
            if (m == 0.0f && q0 == 0.0f && q1 == 0.0f && q2 == 0.0f) continue;
            const int lz2 = i % LS;
            const int ly2 = (i / LS) % LS;
            const int lx2 = i / (LS * LS);
            const int gi = cx0 + lx2, gj = cy0 + ly2, gk = cz0 + lz2;
            if (gi < 0 || gi >= rx || gj < 0 || gj >= ry || gk < 0 || gk >= rz) continue;
            const long long o = (((long long)(gi - x0) * bny) + (gj - y0)) * bnz + (gk - z0);
            atomicAdd(mass + o, m);
            atomicAdd(&g[o].x, q0);
            atomicAdd(&g[o].y, q1);
            atomicAdd(&g[o].z, q2);
        }
    }

    // Box grid momentum -> velocity, zero where there is no mass.
    __global__ void k_to_velocity(const int* __restrict__ bb, int rx, int ry, int rz,
                                  float3* __restrict__ g, const float* __restrict__ mass) {
        int x0, y0, z0, nx, ny, nz;
        box_of(bb, rx, ry, rz, x0, y0, z0, nx, ny, nz);
        const long long total = (long long)nx * ny * nz;
        const long long stride = (long long)gridDim.x * blockDim.x;
        for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < total; q += stride) {
            const float3 a = g[q];
            const float m = mass[q];
            const float inv = (m > 0.0f) ? __frcp_rn(m) : 0.0f;
            g[q] = make_float3(a.x * inv, a.y * inv, a.z * inv);
        }
    }

    // A particle per group of four lanes (a quad). Lanes 0-2 of the quad load
    // float4 0-2 of each of the particle's nine 48-byte z-column windows, so a
    // column is one coalesced request instead of three, and park them in
    // shared memory; each lane then sums the columns (q, q+4, q+8) it owns,
    // the quad adds up its partial sums with shuffles, and lanes 0-2 write one
    // row of the new F each and lane 3 the new position and velocity.
    template <typename Index>
    __global__ __launch_bounds__(kGatherBlock) void k_g2p(
        const float *__restrict__ par_p, const float *__restrict__ par_F,
        const float3 *__restrict__ grid, const int *__restrict__ bb, int rx, int ry, int rz,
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
            const Index base = 3 * (((Index)(bx - x0) * bny + (by - y0)) * bnz + (bz - z0));

            if (q < 3)
            {
#pragma unroll
                for (int col = 0; col < 9; ++col)
                {
                    const Index offset = base + 3 * ((col / 3) * rowstride + (Index)(col % 3) * bnz);
                    mine[col][q] = __ldg(reinterpret_cast<const float4 *>(grid) + (offset >> 2) + q);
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
                const Index offset = base + 3 * (a * rowstride + (Index)b * bnz);
                const float4 s0 = mine[col][0], s1 = mine[col][1], s2 = mine[col][2];
                float3 st[3];
                switch (offset & 3)
                {
                case 0:
                    st[0] = make_float3(s0.x, s0.y, s0.z);
                    st[1] = make_float3(s0.w, s1.x, s1.y);
                    st[2] = make_float3(s1.z, s1.w, s2.x);
                    break;
                case 1:
                    st[0] = make_float3(s0.y, s0.z, s0.w);
                    st[1] = make_float3(s1.x, s1.y, s1.z);
                    st[2] = make_float3(s1.w, s2.x, s2.y);
                    break;
                case 2:
                    st[0] = make_float3(s0.z, s0.w, s1.x);
                    st[1] = make_float3(s1.y, s1.z, s1.w);
                    st[2] = make_float3(s2.x, s2.y, s2.z);
                    break;
                default:
                    st[0] = make_float3(s0.w, s1.x, s1.y);
                    st[1] = make_float3(s1.z, s1.w, s2.x);
                    st[2] = make_float3(s2.y, s2.z, s2.w);
                }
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

    class MpmExplicit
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
                   float p_vol)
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

            const size_t pbytes = sizeof(float) * num_particles_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, 3 * pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_o_p_, 3 * pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, 3 * pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_F_, 9 * pbytes), "cudaMalloc o_F");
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
        // (3, num_particles), deformation gradients o_F (9, num_particles).
        void output(py::array_t<float, py::array::c_style> o_p,
                    py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_F)
        {
            auto bp = o_p.request(), bu = o_u.request(), bF = o_F.request();
            if (bp.ndim != 2 || bp.shape[0] != 3 || bp.shape[1] != num_particles_)
                throw std::runtime_error("o_p must have shape (3, num_particles)");
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != num_particles_)
                throw std::runtime_error("o_F must have shape (9, num_particles)");
            const size_t pbytes = sizeof(float) * num_particles_;
            ck(cudaMemcpy(bp.ptr, d_o_p_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_p");
            ck(cudaMemcpy(bu.ptr, d_o_u_, 3 * pbytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bF.ptr, d_o_F_, 9 * pbytes, cudaMemcpyDeviceToHost), "D2H o_F");
        }

        ~MpmExplicit()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_F_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_F_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x * res_y * res_z
        float len_y_ = 0.0f, dt_ = 0.0f, mu_ = 0.0f, la_ = 0.0f;
        float p_mass_ = 0.0f, p_vol_ = 0.0f;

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
            // a size query only: with a null buffer cub launches nothing
            ck(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, d_counts_, d_starts_, num_tiles_),
               "scan size");
            ck(cudaMalloc(&d_scan_tmp_, scan_bytes_), "cudaMalloc scan");
            ck(cudaMalloc(&d_aos_, sizeof(float4) * 3 * (size_t)std::max(num_particles_, 1)),
               "cudaMalloc aos");
            // + one float4 so the gather's aligned float4 loads stay in bounds
            ck(cudaMalloc(&d_grid_, sizeof(float3) * num_cells_ + sizeof(float4)), "cudaMalloc grid");
            ck(cudaMalloc(&d_mass_, sizeof(float) * num_cells_), "cudaMalloc mass");
        }

        void compute()
        {
            const int n = num_particles_, rx = res_x_, ry = res_y_, rz = res_z_;
            if (n == 0)
                return;
            const int grid = (n + kSortBlock - 1) / kSortBlock;
            const float b_scale = dt_ * p_vol_ * inv_ds_;

            ck(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * num_tiles_), "memset counts");
            k_box_init<<<1, 1>>>(d_bb_, rx, ry, rz);
            k_tile_histogram<<<grid, kSortBlock>>>(d_par_p_, n, inv_ds_, rx, ry, rz, td_, d_counts_,
                                                   d_bb_);
            ck(cub::DeviceScan::ExclusiveSum(d_scan_tmp_, scan_bytes_, d_counts_, d_starts_,
                                             num_tiles_), "scan");
            ck(cudaMemcpyAsync(d_cursor_, d_starts_, sizeof(unsigned int) * num_tiles_,
                               cudaMemcpyDeviceToDevice), "copy cursor");
            k_bucket_pack<<<grid, kSortBlock>>>(d_par_p_, d_par_u_, d_par_F_, n, inv_ds_, rx, ry, rz,
                                                td_, p_mass_, b_scale, mu_, la_, d_cursor_, d_aos_);

            k_clear_box<<<2048, 256>>>(d_bb_, rx, ry, rz, d_grid_, d_mass_);
            k_scatter<<<num_tiles_, kScatterBlock>>>(d_aos_, d_starts_, d_counts_, d_grid_, d_mass_,
                                                     d_bb_, rx, ry, rz, td_, inv_ds_, p_mass_);
            k_to_velocity<<<2048, 256>>>(d_bb_, rx, ry, rz, d_grid_, d_mass_);

            // four lanes per particle; the kernel strides over any remainder
            const int ggrid = (int)std::min<long long>(((long long)n * 4 - 1) / kGatherBlock + 1, 1 << 20);
            if (num_cells_ <= INT_MAX / 3 && n <= INT_MAX / 9)
                k_g2p<int><<<ggrid, kGatherBlock>>>(d_par_p_, d_par_F_, d_grid_, d_bb_, rx, ry, rz, n,
                                                    inv_ds_, dt_, d_o_p_, d_o_u_, d_o_F_);
            else
                k_g2p<long long><<<ggrid, kGatherBlock>>>(d_par_p_, d_par_F_, d_grid_, d_bb_, rx, ry,
                                                          rz, n, inv_ds_, dt_, d_o_p_, d_o_u_, d_o_F_);
        }

        void release()
        {
            cudaFree(d_aos_);
            cudaFree(d_grid_);
            cudaFree(d_mass_);
            cudaFree(d_counts_);
            cudaFree(d_starts_);
            cudaFree(d_cursor_);
            cudaFree(d_bb_);
            cudaFree(d_scan_tmp_);
        }

        float inv_ds_ = 0.0f;
        TileDims td_ = {0, 0, 0};
        int num_tiles_ = 0;

        float4 *d_aos_ = nullptr;
        float3 *d_grid_ = nullptr;
        float *d_mass_ = nullptr;
        unsigned int *d_counts_ = nullptr, *d_starts_ = nullptr, *d_cursor_ = nullptr;
        int *d_bb_ = nullptr;
        void *d_scan_tmp_ = nullptr;
        size_t scan_bytes_ = 0;
    };

} // namespace ref_impl

PYBIND11_MODULE(mpm_explicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one explicit MPM time step";

    py::class_<ref_impl::MpmExplicit>(m, "MpmExplicit")
        .def(py::init<>())
        .def("input", &ref_impl::MpmExplicit::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_F"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("mu"), py::arg("la"),
             py::arg("p_mass"), py::arg("p_vol"),
             "Input the particle positions par_p, velocities par_u and "
             "deformation gradients par_F, set the cell resolution, len_y (ds "
             "= len_y / res_y), the timestep dt, the Lame parameters mu and "
             "la, the particle mass p_mass and rest volume p_vol, copy the "
             "arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::MpmExplicit::exec,
             "Run one explicit MPM time step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::MpmExplicit::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_F"),
             "Output the updated particle positions, velocities and "
             "deformation gradients back into numpy arrays.");
}
