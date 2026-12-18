#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <cub/cub.cuh>

#include <algorithm>

namespace py = pybind11;

namespace ref_impl
{

    // Transfers particle mass and momentum onto a cell-centered grid with a
    // quadratic B-spline kernel, applies the particles' elastic force (fixed
    // corotated model), and converts the result to grid velocity -- the P2G
    // half of an MPM step. The kernel, its derivative, the constitutive model
    // and the update formula are specified in the task description; this block
    // only pins the array formats.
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
    // Three float32 arrays of shape (res_x, res_y, res_z) holding the grid
    // velocity after the force update, zero at any cell whose accumulated
    // mass is zero. Nothing is written to disk: the caller supplies the
    // destination arrays and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Particles are counting-sorted into tiles of 4x4x4 cells (by the cell
    // holding the particle). One block per tile then scatters its particles
    // into a shared-memory copy of the tile plus a one-cell halo (6x6x6, z
    // padded to 12), and adds the result to a float4 {mass, momentum}
    // accumulator in global memory. Only tiles next to an occupied tile are
    // cleared and finalized.
    constexpr int TSX = 4, TSY = 4, TSZ = 4;
    constexpr int LX = TSX + 2, LY = TSY + 2, LZ = TSZ + 2;
    constexpr int NL = LX * LY * LZ;
    constexpr int PZ = 12;
    constexpr int SN = LX * LY * PZ;
    constexpr int kSortBlock = 256;
    constexpr int kScatterBlock = 128;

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
        const int i = min(max((int)floorf(gx), 0), rx - 1) / TSX;
        const int j = min(max((int)floorf(gy), 0), ry - 1) / TSY;
        const int k = min(max((int)floorf(gz), 0), rz - 1) / TSZ;
        return (i * td.ny + j) * td.nz + k;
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

    __global__ void k_tile_histogram(const float *__restrict__ par_p, int n, float inv_ds, int rx,
                                     int ry, int rz, TileDims td, unsigned int *__restrict__ counts)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        atomicAdd(&counts[tile_of(grid_coord(par_p[i], inv_ds), grid_coord(par_p[i + n], inv_ds),
                                  grid_coord(par_p[i + 2 * n], inv_ds), rx, ry, rz, td)], 1u);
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

    // One block per tile: accumulates mass and momentum + dt * force of the
    // tile's particles into shared memory, then adds them to acc.
    __global__ __launch_bounds__(kScatterBlock, 10) void k_scatter(
        const float4 *__restrict__ aos, const unsigned int *__restrict__ starts,
        const unsigned int *__restrict__ counts, float *__restrict__ acc, int rx, int ry, int rz,
        TileDims td, float inv_ds, float p_mass)
    {
        __shared__ float sh[4 * SN];

        const int t = blockIdx.x;
        const unsigned int cnt = counts[t];
        if (cnt == 0u) return;
        const unsigned int st = starts[t];

        for (int i = threadIdx.x; i < NL; i += blockDim.x)
        {
            const int si = (i / LZ) * PZ + i % LZ;
#pragma unroll
            for (int c = 0; c < 4; ++c) sh[c * SN + si] = 0.0f;
        }
        __syncthreads();

        const int tz = t % td.nz;
        const int ty = (t / td.nz) % td.ny;
        const int tx = t / (td.nz * td.ny);
        const float ox = (float)(tx * TSX - 1);
        const float oy = (float)(ty * TSY - 1);
        const float oz = (float)(tz * TSZ - 1);

        for (unsigned int p = threadIdx.x; p < cnt; p += blockDim.x)
        {
            const long long a3 = (long long)(st + p) * 3;
            const float4 q0 = aos[a3];
            const float4 q1 = aos[a3 + 1];
            const float4 q2 = aos[a3 + 2];

            const float B[9] = {q1.z, q1.w, q2.x, q1.w, q2.y, q2.z, q2.x, q2.z, q2.w};
            const float A[3] = {q0.w, q1.x, q1.y};

            const float lx = grid_coord(q0.x, inv_ds) - ox, ly = grid_coord(q0.y, inv_ds) - oy,
                        lz = grid_coord(q0.z, inv_ds) - oz;
            const int bx = min(max((int)floorf(lx - 1.0f), 0), TSX - 1);
            const int by = min(max((int)floorf(ly - 1.0f), 0), TSY - 1);
            const int bz = min(max((int)floorf(lz - 1.0f), 0), TSZ - 1);

            float wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
            bspline(lx - (float)bx - 0.5f, wx, dwx);
            bspline(ly - (float)by - 0.5f, wy, dwy);
            bspline(lz - (float)bz - 0.5f, wz, dwz);

#pragma unroll
            for (int a = 0; a < 3; ++a)
            {
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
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
                    const int row = ((bx + a) * LY + (by + b)) * PZ + bz;
#pragma unroll
                    for (int c = 0; c < 3; ++c)
                    {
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

        const int cx0 = tx * TSX - 1, cy0 = ty * TSY - 1, cz0 = tz * TSZ - 1;
        for (int i = threadIdx.x; i < NL; i += blockDim.x)
        {
            const int si = (i / LZ) * PZ + i % LZ;
            const float m = sh[si];
            const float q0 = sh[SN + si];
            const float q1 = sh[2 * SN + si];
            const float q2 = sh[3 * SN + si];
            if (m == 0.0f && q0 == 0.0f && q1 == 0.0f && q2 == 0.0f) continue;
            const int lz2 = i % LZ;
            const int ly2 = (i / LZ) % LY;
            const int lx2 = i / (LZ * LY);
            const int gi = cx0 + lx2, gj = cy0 + ly2, gk = cz0 + lz2;
            if (gi < 0 || gi >= rx || gj < 0 || gj >= ry || gk < 0 || gk >= rz) continue;
            const long long o = (((long long)gi * ry + gj) * rz + gk) * 4;
            atomicAdd(acc + o, m);
            atomicAdd(acc + o + 1, q0);
            atomicAdd(acc + o + 2, q1);
            atomicAdd(acc + o + 3, q2);
        }
    }

    __device__ __forceinline__ bool tile_touched(const unsigned int *__restrict__ counts, int t,
                                                 TileDims td)
    {
        const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
        for (int a = max(tx - 1, 0); a <= min(tx + 1, td.nx - 1); ++a)
            for (int b = max(ty - 1, 0); b <= min(ty + 1, td.ny - 1); ++b)
                for (int c = max(tz - 1, 0); c <= min(tz + 1, td.nz - 1); ++c)
                    if (counts[(a * td.ny + b) * td.nz + c] != 0u) return true;
        return false;
    }

    // Lists the tiles an occupied tile's stencils can reach.
    __global__ void k_candidates(const unsigned int *__restrict__ counts, TileDims td,
                                 int *__restrict__ cand, unsigned int *__restrict__ ncand)
    {
        const int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= td.nx * td.ny * td.nz) return;
        if (tile_touched(counts, t, td)) cand[atomicAdd(ncand, 1u)] = t;
    }

    __global__ void k_clear_list(const int *__restrict__ cand, const unsigned int *__restrict__ ncand,
                                 float4 *__restrict__ acc, int rx, int ry, int rz, TileDims td)
    {
        const int cells = TSX * TSY * TSZ;
        for (int b = blockIdx.x; b < (int)*ncand; b += gridDim.x)
        {
            const int t = cand[b];
            const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
            for (int i = threadIdx.x; i < cells; i += blockDim.x)
            {
                const int lz = i % TSZ, ly = (i / TSZ) % TSY, lx = i / (TSZ * TSY);
                const int gi = tx * TSX + lx, gj = ty * TSY + ly, gk = tz * TSZ + lz;
                if (gi >= rx || gj >= ry || gk >= rz) continue;
                acc[((long long)gi * ry + gj) * rz + gk] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    }

    // Grid velocity of the listed tiles' cells: momentum / mass, zero without mass.
    __global__ void k_finalize_list(const int *__restrict__ cand,
                                    const unsigned int *__restrict__ ncand,
                                    const float4 *__restrict__ acc, int rx, int ry, int rz,
                                    TileDims td, float *__restrict__ ox, float *__restrict__ oy,
                                    float *__restrict__ oz)
    {
        const int cells = TSX * TSY * TSZ;
        for (int b = blockIdx.x; b < (int)*ncand; b += gridDim.x)
        {
            const int t = cand[b];
            const int tz = t % td.nz, ty = (t / td.nz) % td.ny, tx = t / (td.nz * td.ny);
            for (int i = threadIdx.x; i < cells; i += blockDim.x)
            {
                const int lz = i % TSZ, ly = (i / TSZ) % TSY, lx = i / (TSZ * TSY);
                const int gi = tx * TSX + lx, gj = ty * TSY + ly, gk = tz * TSZ + lz;
                if (gi >= rx || gj >= ry || gk >= rz) continue;
                const long long c = ((long long)gi * ry + gj) * rz + gk;
                const float4 a = acc[c];
                const float inv = (a.x > 0.0f) ? (1.0f / a.x) : 0.0f;
                ox[c] = a.y * inv;
                oy[c] = a.z * inv;
                oz[c] = a.w * inv;
            }
        }
    }

    class P2gMpm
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
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_u_, 3 * pbytes), "cudaMalloc par_u");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_o_x_, gbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, gbytes), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, gbytes), "cudaMalloc o_z");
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
        // arrays, each of shape (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_y,
                    py::array_t<float, py::array::c_style> o_z)
        {
            auto bx = o_x.request(), by = o_y.request(), bz = o_z.request();
            auto grid = [&](const py::buffer_info &b)
            {
                return b.ndim == 3 && b.shape[0] == res_x_ && b.shape[1] == res_y_ &&
                       b.shape[2] == res_z_;
            };
            if (!grid(bx))
                throw std::runtime_error("o_x must have shape (res_x, res_y, res_z)");
            if (!grid(by))
                throw std::runtime_error("o_y must have shape (res_x, res_y, res_z)");
            if (!grid(bz))
                throw std::runtime_error("o_z must have shape (res_x, res_y, res_z)");
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMemcpy(bx.ptr, d_o_x_, gbytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(by.ptr, d_o_y_, gbytes, cudaMemcpyDeviceToHost), "D2H o_y");
            ck(cudaMemcpy(bz.ptr, d_o_z_, gbytes, cudaMemcpyDeviceToHost), "D2H o_z");
        }

        ~P2gMpm()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_u_);
            cudaFree(d_par_F_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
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

        // Output device buffers, laid out exactly as o_x, o_y and o_z:
        // float32, (res_x, res_y, res_z), row-major. compute() writes the
        // result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            inv_ds_ = (float)res_y_ / len_y_;
            td_.nx = (res_x_ + TSX - 1) / TSX;
            td_.ny = (res_y_ + TSY - 1) / TSY;
            td_.nz = (res_z_ + TSZ - 1) / TSZ;
            num_tiles_ = td_.nx * td_.ny * td_.nz;

            ck(cudaMalloc(&d_acc_, sizeof(float4) * num_cells_), "cudaMalloc acc");
            ck(cudaMalloc(&d_cand_, sizeof(int) * num_tiles_), "cudaMalloc cand");
            ck(cudaMalloc(&d_ncand_, sizeof(unsigned int)), "cudaMalloc ncand");
            ck(cudaMalloc(&d_counts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc counts");
            ck(cudaMalloc(&d_starts_, sizeof(unsigned int) * num_tiles_), "cudaMalloc starts");
            ck(cudaMalloc(&d_cursor_, sizeof(unsigned int) * num_tiles_), "cudaMalloc cursor");
            // a size query only: with a null buffer cub launches nothing
            ck(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, d_counts_, d_starts_, num_tiles_),
               "scan size");
            ck(cudaMalloc(&d_scan_tmp_, scan_bytes_), "cudaMalloc scan");
            ck(cudaMalloc(&d_aos_, sizeof(float4) * 3 * (size_t)std::max(num_particles_, 1)),
               "cudaMalloc aos");
        }

        void compute()
        {
            const int n = num_particles_, rx = res_x_, ry = res_y_, rz = res_z_;
            ck(cudaFuncSetAttribute(k_scatter, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
               "carveout");

            ck(cudaMemsetAsync(d_o_x_, 0, sizeof(float) * num_cells_), "memset o_x");
            ck(cudaMemsetAsync(d_o_y_, 0, sizeof(float) * num_cells_), "memset o_y");
            ck(cudaMemsetAsync(d_o_z_, 0, sizeof(float) * num_cells_), "memset o_z");
            if (n == 0)
                return;

            const int grid = (n + kSortBlock - 1) / kSortBlock;
            const float b_scale = dt_ * p_vol_ * inv_ds_;
            ck(cudaMemsetAsync(d_counts_, 0, sizeof(unsigned int) * num_tiles_), "memset counts");
            k_tile_histogram<<<grid, kSortBlock>>>(d_par_p_, n, inv_ds_, rx, ry, rz, td_, d_counts_);
            ck(cudaMemsetAsync(d_ncand_, 0, sizeof(unsigned int)), "memset ncand");
            k_candidates<<<(num_tiles_ + 255) / 256, 256>>>(d_counts_, td_, d_cand_, d_ncand_);
            ck(cub::DeviceScan::ExclusiveSum(d_scan_tmp_, scan_bytes_, d_counts_, d_starts_,
                                             num_tiles_), "scan");
            ck(cudaMemcpyAsync(d_cursor_, d_starts_, sizeof(unsigned int) * num_tiles_,
                               cudaMemcpyDeviceToDevice), "copy cursor");
            k_clear_list<<<512, 128>>>(d_cand_, d_ncand_, reinterpret_cast<float4 *>(d_acc_),
                                       rx, ry, rz, td_);
            k_bucket_pack<<<grid, kSortBlock>>>(d_par_p_, d_par_u_, d_par_F_, n, inv_ds_, rx, ry, rz,
                                                td_, p_mass_, b_scale, mu_, la_, d_cursor_, d_aos_);
            k_scatter<<<num_tiles_, kScatterBlock>>>(d_aos_, d_starts_, d_counts_, d_acc_, rx, ry,
                                                     rz, td_, inv_ds_, p_mass_);
            k_finalize_list<<<512, 128>>>(d_cand_, d_ncand_, reinterpret_cast<const float4 *>(d_acc_),
                                          rx, ry, rz, td_, d_o_x_, d_o_y_, d_o_z_);
        }

        void release()
        {
            cudaFree(d_cand_);
            cudaFree(d_ncand_);
            cudaFree(d_aos_);
            cudaFree(d_acc_);
            cudaFree(d_counts_);
            cudaFree(d_starts_);
            cudaFree(d_cursor_);
            cudaFree(d_scan_tmp_);
        }

        float inv_ds_ = 0.0f;
        TileDims td_ = {0, 0, 0};
        int num_tiles_ = 0;

        float4 *d_aos_ = nullptr;
        float *d_acc_ = nullptr;
        unsigned int *d_counts_ = nullptr, *d_starts_ = nullptr, *d_cursor_ = nullptr;
        void *d_scan_tmp_ = nullptr;
        size_t scan_bytes_ = 0;
        int *d_cand_ = nullptr;
        unsigned int *d_ncand_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(p2g_mpm_ref, m)
{
    m.doc() = "pybind11 + CUDA: MPM particle-to-grid transfer with elastic force";

    py::class_<ref_impl::P2gMpm>(m, "P2gMpm")
        .def(py::init<>())
        .def("input", &ref_impl::P2gMpm::input,
             py::arg("par_p"), py::arg("par_u"), py::arg("par_F"),
             py::arg("res_x"), py::arg("res_y"), py::arg("res_z"),
             py::arg("len_y"), py::arg("dt"), py::arg("mu"), py::arg("la"),
             py::arg("p_mass"), py::arg("p_vol"),
             "Input the particle positions par_p, velocities par_u and "
             "deformation gradients par_F, set the cell resolution, len_y (ds "
             "= len_y / res_y), the timestep dt, the Lame parameters mu and "
             "la, the particle mass p_mass and rest volume p_vol, copy the "
             "arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::P2gMpm::exec,
             "Run the particle-to-grid transfer and elastic force update on "
             "the GPU and return the GPU time in milliseconds (measured with "
             "CUDA events around compute()).")
        .def("output", &ref_impl::P2gMpm::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the grid velocity u_x, u_y, u_z fields back into numpy "
             "arrays, zero where no mass was accumulated.");
}
