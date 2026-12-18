#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <algorithm>
#include <climits>

namespace py = pybind11;

namespace ref_impl
{

    // Advances the particle state of an MPM step from a cell-centered grid
    // velocity field: each particle interpolates its new velocity with a
    // quadratic B-spline, evaluates the velocity gradient from the kernel
    // derivative, and updates its deformation gradient and position over one
    // timestep -- the G2P half of an MPM step. The kernel, its derivative,
    // the gradient definition and the update formulas are specified in the
    // task description; this block only pins the array formats.
    //
    // --- input format ------------------------------------------------------
    // The particle arrays are float32 and C-contiguous, so a row runs
    // contiguously over particles:
    //
    //   par_p[c, n]  shape (3, num_particles): position of particle n along
    //                axis c (rows 0/1/2 = x/y/z), in physical units
    //   par_F[r, n]  shape (9, num_particles): deformation gradient of
    //                particle n; row 3*a + b holds F[a][b], a and b over
    //                x, y, z
    //
    // No particle velocity is input: the transfer replaces it outright with
    // the interpolated grid velocity. The grid fields u_x, u_y, u_z are
    // float32 arrays of shape (res_x, res_y, res_z); the resolution is
    // inferred from them and the three must agree. The scalars are the
    // physical y-length len_y and the timestep dt. Dividing a position by
    // ds = len_y / res_y puts it in grid units, from which the base cell of a
    // particle's 3x3x3 stencil is floor(x_g - 1) along each axis.
    //
    // --- output format -----------------------------------------------------
    // The updated particle state, in the same particle order as the input:
    // the new positions (3, num_particles), the new velocities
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

    // The grid box the particles' stencils cover is found first (a reduction
    // over the particle cells), and the three velocity fields inside it are
    // interleaved into one float3 array, so each of a particle's nine 3-cell
    // z-columns is one 36-byte run. The gather then gives each particle four
    // lanes (see k_g2p_fused).
    constexpr int kBlock = 256;
    constexpr int kFusedBlock = 256;

    __device__ __forceinline__ float grid_position(float p, float inv_ds)
    {
        return p * inv_ds;
    }

    __global__ void k_bb_init(int *__restrict__ bb, int rx, int ry, int rz)
    {
        bb[0] = rx; bb[1] = ry; bb[2] = rz;
        bb[3] = -1; bb[4] = -1; bb[5] = -1;
    }

    // bb = {min cell x, y, z, max cell x, y, z} over the particles, cells being
    // floor(x_g) clamped to the grid.
    __global__ void k_bbox(const float *__restrict__ par_p, int n, float inv_ds, int rx, int ry,
                           int rz, int *__restrict__ bb)
    {
        const int res[3] = {rx, ry, rz};
        int lo[3] = {INT_MAX, INT_MAX, INT_MAX};
        int hi[3] = {INT_MIN, INT_MIN, INT_MIN};
        const int stride = gridDim.x * blockDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                const int cell = min(max((int)floorf(grid_position(__ldcs(par_p + (long long)c * n + i),
                                                                   inv_ds)), 0), res[c] - 1);
                lo[c] = min(lo[c], cell);
                hi[c] = max(hi[c], cell);
            }
        }
        __shared__ int slo[3][32], shi[3][32];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
            {
                lo[c] = min(lo[c], __shfl_down_sync(0xffffffffu, lo[c], o));
                hi[c] = max(hi[c], __shfl_down_sync(0xffffffffu, hi[c], o));
            }
            if ((threadIdx.x & 31) == 0)
            {
                slo[c][threadIdx.x >> 5] = lo[c];
                shi[c][threadIdx.x >> 5] = hi[c];
            }
        }
        __syncthreads();
        if (threadIdx.x < 3)
        {
            const int c = threadIdx.x;
            int l = INT_MAX, h = INT_MIN;
            for (int w = 0; w < (int)(blockDim.x >> 5); ++w)
            {
                l = min(l, slo[c][w]);
                h = max(h, shi[c][w]);
            }
            atomicMin(&bb[c], l);
            atomicMax(&bb[3 + c], h);
        }
    }

    // The packed box: the particle cells' box grown by one cell per side.
    __device__ __forceinline__ void box_of(const int *__restrict__ bb, int rx, int ry, int rz,
                                           int &x0, int &y0, int &z0, int &nx, int &ny, int &nz)
    {
        const int res[3] = {rx, ry, rz};
        int c0[3], c1[3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            c0[c] = max(bb[c] - 1, 0);
            c1[c] = min(bb[3 + c] + 1, res[c] - 1);
            if (c1[c] < c0[c]) { c0[c] = 0; c1[c] = res[c] - 1; }
        }
        x0 = c0[0]; y0 = c0[1]; z0 = c0[2];
        nx = c1[0] - c0[0] + 1; ny = c1[1] - c0[1] + 1; nz = c1[2] - c0[2] + 1;
    }

    template <typename Index>
    __global__ void k_pack_box(const int *__restrict__ bb, const float *__restrict__ ux,
                               const float *__restrict__ uy, const float *__restrict__ uz, int rx,
                               int ry, int rz, float3 *__restrict__ pack)
    {
        int x0, y0, z0, nx, ny, nz;
        box_of(bb, rx, ry, rz, x0, y0, z0, nx, ny, nz);
        const Index total = (Index)nx * ny * nz;
        const Index stride = (Index)gridDim.x * blockDim.x;
        for (Index q = (Index)blockIdx.x * blockDim.x + threadIdx.x; q < total; q += stride)
        {
            const int lz = (int)(q % nz), ly = (int)((q / nz) % ny), lx = (int)(q / ((Index)nz * ny));
            const Index c = ((Index)(x0 + lx) * ry + (y0 + ly)) * rz + (z0 + lz);
            pack[q] = make_float3(ux[c], uy[c], uz[c]);
        }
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

    // A particle per group of four lanes (a quad). Lanes 0-2 of the quad load
    // float4 0-2 of each of the particle's nine 48-byte z-column windows, so a
    // column is one coalesced request instead of three, and park them in
    // shared memory; each lane then sums the columns (q, q+4, q+8) it owns,
    // the quad adds up its partial sums with shuffles, and lanes 0-2 write one
    // row of the new F each and lane 3 the new position and velocity.
    template <typename Index>
    __global__ __launch_bounds__(kFusedBlock) void k_g2p_fused(
        const float *__restrict__ par_p, const float *__restrict__ par_F,
        const float3 *__restrict__ pack, const int *__restrict__ bb, int rx, int ry, int rz,
        int n, float inv_ds, float dt, float *__restrict__ o_p, float *__restrict__ o_u,
        float *__restrict__ o_F)
    {
        __shared__ float4 win[kFusedBlock / 4][9][3];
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

            const float gx = grid_position(px, inv_ds);
            const float gy = grid_position(py, inv_ds);
            const float gz = grid_position(pz, inv_ds);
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
                    mine[col][q] = __ldg(reinterpret_cast<const float4 *>(pack) + (offset >> 2) + q);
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

    class G2pMpm
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> par_F,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y,
                   float dt)
        {
            auto bp = par_p.request(), bF = par_F.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bF.ndim != 2 || bF.shape[0] != 9 || bF.shape[1] != bp.shape[1])
                throw std::runtime_error("par_F must have shape (9, num_particles)");
            if (bx.ndim != 3)
                throw std::runtime_error("u_x must have shape (res_x, res_y, res_z)");
            if (by.ndim != 3 || by.shape != bx.shape)
                throw std::runtime_error("u_y must have shape (res_x, res_y, res_z)");
            if (bz.ndim != 3 || bz.shape != bx.shape)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z)");
            if (!(len_y > 0.0f))
                throw std::runtime_error("len_y must be positive");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(bx.shape[0]);
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            len_y_ = len_y;
            dt_ = dt;

            const size_t pbytes = sizeof(float) * num_particles_;
            const size_t gbytes = sizeof(float) * num_cells_;
            ck(cudaMalloc(&d_par_p_, 3 * pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_par_F_, 9 * pbytes), "cudaMalloc par_F");
            ck(cudaMalloc(&d_u_x_, gbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, gbytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, gbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_p_, 3 * pbytes), "cudaMalloc o_p");
            ck(cudaMalloc(&d_o_u_, 3 * pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_F_, 9 * pbytes), "cudaMalloc o_F");
            ck(cudaMemcpy(d_par_p_, bp.ptr, 3 * pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_par_F_, bF.ptr, 9 * pbytes, cudaMemcpyHostToDevice), "H2D par_F");
            ck(cudaMemcpy(d_u_x_, bx.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, gbytes, cudaMemcpyHostToDevice), "H2D u_z");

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

        ~G2pMpm()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_par_F_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_p_);
            cudaFree(d_o_u_);
            cudaFree(d_o_F_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0; // inferred from u_x's shape
        size_t num_cells_ = 0;                  // res_x * res_y * res_z
        float len_y_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_p and par_F: float32,
        // (3, num_particles) and (9, num_particles), row-major. compute() may
        // overwrite them.
        float *d_par_p_ = nullptr;
        float *d_par_F_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // (res_x, res_y, res_z), row-major. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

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
            // + one float4 so the last column's aligned float4 loads stay in bounds
            ck(cudaMalloc(&d_pack_, sizeof(float3) * num_cells_ + sizeof(float4)), "cudaMalloc pack");
            ck(cudaMalloc(&d_bb_, sizeof(int) * 6), "cudaMalloc bb");
        }

        void compute()
        {
            if (num_particles_ == 0)
                return;
            k_bb_init<<<1, 1>>>(d_bb_, res_x_, res_y_, res_z_);
            k_bbox<<<1024, kBlock>>>(d_par_p_, num_particles_, inv_ds_, res_x_, res_y_, res_z_, d_bb_);
            if (num_cells_ <= INT_MAX / 3 && num_particles_ <= INT_MAX / 9)
                run_update<int>();
            else
                run_update<long long>();
        }

        void release()
        {
            cudaFree(d_pack_);
            cudaFree(d_bb_);
        }

        template <typename Index>
        void run_update()
        {
            k_pack_box<Index><<<2048, kBlock>>>(d_bb_, d_u_x_, d_u_y_, d_u_z_, res_x_, res_y_, res_z_,
                                                d_pack_);
            // four lanes per particle; the kernel strides over any remainder
            const int fgrid = (int)std::min<long long>(((long long)num_particles_ * 4 - 1) / kFusedBlock + 1, 1 << 20);
            k_g2p_fused<Index><<<fgrid, kFusedBlock>>>(d_par_p_, d_par_F_, d_pack_, d_bb_, res_x_,
                                                        res_y_, res_z_, num_particles_, inv_ds_, dt_,
                                                        d_o_p_, d_o_u_, d_o_F_);
        }

        float inv_ds_ = 0.0f;
        float3 *d_pack_ = nullptr;
        int *d_bb_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(g2p_mpm_ref, m)
{
    m.doc() = "pybind11 + CUDA: MPM grid-to-particle update";

    py::class_<ref_impl::G2pMpm>(m, "G2pMpm")
        .def(py::init<>())
        .def("input", &ref_impl::G2pMpm::input,
             py::arg("par_p"), py::arg("par_F"),
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"), py::arg("dt"),
             "Input the particle positions par_p and deformation gradients "
             "par_F, the grid velocity fields u_x, u_y, u_z (resolution "
             "inferred from their shapes), len_y (ds = len_y / res_y) and the "
             "timestep dt, copy the arrays to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &ref_impl::G2pMpm::exec,
             "Run the grid-to-particle update on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::G2pMpm::output,
             py::arg("o_p"), py::arg("o_u"), py::arg("o_F"),
             "Output the updated particle positions, velocities and "
             "deformation gradients back into numpy arrays.");
}
