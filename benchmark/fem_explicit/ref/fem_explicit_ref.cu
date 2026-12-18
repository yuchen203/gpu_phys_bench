#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Runs one explicit integration step of a finite-element elastic solid:
    // each tetrahedron compares its current shape with its rest shape, the
    // stress that follows is turned into forces on its four vertices, and one
    // forward Euler step advances the vertices under them. The deformation
    // gradient, the constitutive model, the nodal forces, the lumped mass and
    // the integrator are specified in the task description; this block only
    // pins the array formats. Nothing constrains how the forces are gathered
    // onto the vertices, or how the mesh is stored internally.
    //
    // --- input format ------------------------------------------------------
    // All arrays are C-contiguous. The three vertex arrays share a layout, so
    // a row runs contiguously over vertices:
    //
    //   par_x[c, n]     shape (3, num_verts): current position of vertex n
    //                   along axis c (rows 0/1/2 = x/y/z)
    //   par_v[c, n]     shape (3, num_verts): its velocity
    //   par_rest[c, n]  shape (3, num_verts): its rest position, the
    //                   undeformed configuration the strain is measured from
    //
    // The mesh is an unordered list of tetrahedra:
    //
    //   tet[k, t]       shape (4, num_tets), int32: the four vertex indices of
    //                   tetrahedron t, rows 0/1/2/3 = i0/i1/i2/i3
    //
    // The vertex count is inferred from par_x, and the tetrahedron count from
    // tet. The scalars are the density rho, the Lame parameters mu and lam,
    // and the timestep dt.
    //
    // --- output format -----------------------------------------------------
    // The vertex positions o_x and velocities o_v after the step, each float32
    // of shape (3, num_verts), in the same vertex order as the input. Nothing is
    // written to disk: the caller supplies the destination arrays and output()
    // fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Threads per block of the vertex and binning kernels, and of the element kernel.
    static const int TB = 256;
    static const int EB = 224;
    // Per-block shared-memory hash table of vertex accumulators (HT slots).
    static const int HT_BITS = 9;
    static const int HT = 1 << HT_BITS;
    // Tetrahedra are binned by the rest position of their first vertex into a Morton-ordered
    // grid of 2^(3 rbits) bins (rbits <= RBITS_MAX), aiming at CELLT tetrahedra per bin; a
    // bin holds its mean share plus CAPADD, and the overflow goes to a spill list.
    static const int CELLT = 128;
    static const int RBITS_MAX = 5;
    static const int CAPADD = 32;

    // Order-preserving float <-> int map, for atomicMin/atomicMax on floats.

    __device__ __forceinline__ int ford(float f)
    {
        int i = __float_as_int(f);
        return i >= 0 ? i : (i ^ 0x7fffffff);
    }
    __device__ __forceinline__ float unford(int i)
    {
        return __int_as_float(i >= 0 ? i : (i ^ 0x7fffffff));
    }

    // bb[0..2] / bb[3..5]: lower / upper rest bounds (as ford keys); bb[6]: spill count.
    __global__ void k_seed(int *bb)
    {
#pragma unroll
        for (int c = 0; c < 3; ++c) { bb[c] = 0x7fffffff; bb[3 + c] = (int)0x80000000; }
    }

    // vr[2i] = current position, vr[2i + 1] = rest position of vertex i; rest bounds into bb.
    __global__ void k_pack(const float *__restrict__ px, const float *__restrict__ pr,
                           int n, float4 *__restrict__ vr, int *bb)
    {
        __shared__ int sm[6][32];
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        int lo[3] = {0x7fffffff, 0x7fffffff, 0x7fffffff};
        int hi[3] = {(int)0x80000000, (int)0x80000000, (int)0x80000000};
        if (i < n)
        {
            vr[2 * i] = make_float4(px[i], px[n + i], px[2 * n + i], 0.f);
            float r0 = pr[i], r1 = pr[n + i], r2 = pr[2 * n + i];
            vr[2 * i + 1] = make_float4(r0, r1, r2, 0.f);
            lo[0] = hi[0] = ford(r0);
            lo[1] = hi[1] = ford(r1);
            lo[2] = hi[2] = ford(r2);
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                lo[c] = min(lo[c], __shfl_down_sync(0xffffffff, lo[c], d));
                hi[c] = max(hi[c], __shfl_down_sync(0xffffffff, hi[c], d));
            }
        int w = threadIdx.x >> 5, l = threadIdx.x & 31;
        if (l == 0)
#pragma unroll
            for (int c = 0; c < 3; ++c) { sm[c][w] = lo[c]; sm[3 + c][w] = hi[c]; }
        __syncthreads();
        int nw = blockDim.x >> 5;
        if (threadIdx.x < 3)
        {
            int c = threadIdx.x, a = sm[c][0], b = sm[3 + c][0];
            for (int k = 1; k < nw; ++k) { a = min(a, sm[c][k]); b = max(b, sm[3 + c][k]); }
            atomicMin(&bb[c], a);
            atomicMax(&bb[3 + c], b);
        }
    }

    __device__ __forceinline__ unsigned spread3(unsigned v)
    {
        v &= 0x3ffu;
        v = (v | (v << 16)) & 0xff0000ffu;
        v = (v | (v << 8)) & 0x0300f00fu;
        v = (v | (v << 4)) & 0x030c30c3u;
        v = (v | (v << 2)) & 0x09249249u;
        return v;
    }

    // Assign each tetrahedron a slot in the bin of its first vertex's rest position, or a
    // place in the spill list when the bin is full.
    __global__ void k_bin(const int *__restrict__ tet, const float4 *__restrict__ vr,
                          const int *__restrict__ bb, int nt, int rbits, int cap,
                          int *__restrict__ cur, int *__restrict__ dst,
                          int *__restrict__ nspill)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= nt) return;
        int r = 1 << rbits;
        float4 p = vr[2 * tet[s] + 1];
        float pc[3] = {p.x, p.y, p.z};
        unsigned m = 0;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            float lo = unford(bb[c]), hi = unford(bb[3 + c]);
            float sc = (float)r / fmaxf(hi - lo, 1e-30f);
            int q = (int)((pc[c] - lo) * sc);
            q = min(r - 1, max(0, q));
            m |= spread3((unsigned)q) << c;
        }
        int k = atomicAdd(&cur[m], 1);
        dst[s] = k < cap ? (int)m * cap + k : -1 - atomicAdd(nspill, 1);
    }

    // Scatter the tetrahedra (as int4) to their bin slots or spill places.
    __global__ void k_place(const int *__restrict__ tet, const int *__restrict__ dst,
                            int nt, int4 *__restrict__ bins, int4 *__restrict__ spill)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= nt) return;
        int d = dst[s];
        int4 e = make_int4(tet[s], tet[(size_t)nt + s],
                           tet[(size_t)2 * nt + s], tet[(size_t)3 * nt + s]);
        if (d >= 0) bins[d] = e;
        else spill[-1 - d] = e;
    }

    // Forces on vertices i1, i2, i3 of one tetrahedron (the columns of H = -V P B^T) and
    // the lumped mass share q = rho V / 4.
    __device__ __forceinline__ void element(int4 t, const float4 *__restrict__ vr,
                                            float rho, float mu, float lam,
                                            float H[3][3], float &q)
    {
        const int id[4] = {t.x, t.y, t.z, t.w};
        float X[4][3], x[4][3];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float4 c = vr[2 * id[k]], r = vr[2 * id[k] + 1];
            x[k][0] = c.x; x[k][1] = c.y; x[k][2] = c.z;
            X[k][0] = r.x; X[k][1] = r.y; X[k][2] = r.z;
        }

        float dm[3][3], ds[3][3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
#pragma unroll
            for (int e = 0; e < 3; ++e)
            {
                dm[c][e] = X[e + 1][c] - X[0][c];
                ds[c][e] = x[e + 1][c] - x[0][c];
            }

        float detm = dm[0][0] * (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1])
                   - dm[0][1] * (dm[1][0] * dm[2][2] - dm[1][2] * dm[2][0])
                   + dm[0][2] * (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]);
        float vol = detm * (1.f / 6.f);
        float inv = 1.f / detm;

        float B[3][3];
        B[0][0] = (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1]) * inv;
        B[0][1] = (dm[0][2] * dm[2][1] - dm[0][1] * dm[2][2]) * inv;
        B[0][2] = (dm[0][1] * dm[1][2] - dm[0][2] * dm[1][1]) * inv;
        B[1][0] = (dm[1][2] * dm[2][0] - dm[1][0] * dm[2][2]) * inv;
        B[1][1] = (dm[0][0] * dm[2][2] - dm[0][2] * dm[2][0]) * inv;
        B[1][2] = (dm[0][2] * dm[1][0] - dm[0][0] * dm[1][2]) * inv;
        B[2][0] = (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]) * inv;
        B[2][1] = (dm[0][1] * dm[2][0] - dm[0][0] * dm[2][1]) * inv;
        B[2][2] = (dm[0][0] * dm[1][1] - dm[0][1] * dm[1][0]) * inv;

        float F[3][3];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float v = 0.f;
#pragma unroll
                for (int c = 0; c < 3; ++c) v += ds[a][c] * B[c][b];
                F[a][b] = v;
            }

        float C[3][3];
        C[0][0] = F[1][1] * F[2][2] - F[2][1] * F[1][2];
        C[1][0] = F[2][1] * F[0][2] - F[0][1] * F[2][2];
        C[2][0] = F[0][1] * F[1][2] - F[1][1] * F[0][2];
        C[0][1] = F[1][2] * F[2][0] - F[2][2] * F[1][0];
        C[1][1] = F[2][2] * F[0][0] - F[0][2] * F[2][0];
        C[2][1] = F[0][2] * F[1][0] - F[1][2] * F[0][0];
        C[0][2] = F[1][0] * F[2][1] - F[2][0] * F[1][1];
        C[1][2] = F[2][0] * F[0][1] - F[0][0] * F[2][1];
        C[2][2] = F[0][0] * F[1][1] - F[1][0] * F[0][1];
        float J = F[0][0] * C[0][0] + F[1][0] * C[1][0] + F[2][0] * C[2][0];

        // P = mu F + (lam log J - mu) cof(F) / J
        float kk = (lam * logf(J) - mu) / J;
        float P[3][3];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) P[a][b] = mu * F[a][b] + kk * C[a][b];

#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float v = 0.f;
#pragma unroll
                for (int c = 0; c < 3; ++c) v += P[a][c] * B[b][c];
                H[a][b] = -vol * v;
            }
        q = rho * vol * 0.25f;
    }

    __device__ __forceinline__ void global_add(float *force, float *mass, int nv,
                                               int vid, float fx, float fy, float fz,
                                               float q)
    {
        atomicAdd(&force[vid], fx);
        atomicAdd(&force[(size_t)nv + vid], fy);
        atomicAdd(&force[(size_t)2 * nv + vid], fz);
        atomicAdd(&mass[vid], q);
    }

    // Accumulate a vertex contribution in the block's hash table; a slot taken by another
    // vertex sends the contribution straight to global memory.
    __device__ __forceinline__ void stage(int *__restrict__ hkey, short *__restrict__ hlist,
                                          int *__restrict__ nlist, float *__restrict__ hx,
                                          float *__restrict__ hy, float *__restrict__ hz,
                                          float *__restrict__ hm,
                                          int vid, float fx, float fy, float fz, float q,
                                          float *force, float *mass, int nv)
    {
        int s = (int)(((unsigned)vid * 2654435761u) >> (32 - HT_BITS));
        int k = hkey[s];
        if (k == -1)
        {
            k = atomicCAS(&hkey[s], -1, vid);
            if (k == -1)
            {
                hlist[atomicAdd(nlist, 1)] = (short)s;
                k = vid;
            }
        }
        if (k == vid)
        {
            atomicAdd(&hx[s], fx);
            atomicAdd(&hy[s], fy);
            atomicAdd(&hz[s], fz);
            atomicAdd(&hm[s], q);
        }
        else
        {
            global_add(force, mass, nv, vid, fx, fy, fz, q);
        }
    }

    // One block per bin: evaluate its tetrahedra, accumulate in shared memory, then flush
    // each touched vertex once with global atomics.
    __global__ __launch_bounds__(EB)
    void k_element(const int4 *__restrict__ bins, const int *__restrict__ cur, int cap,
                   const float4 *__restrict__ vr, float *force, float *mass,
                   int nv, float rho, float mu, float lam)
    {
        __shared__ int hkey[HT];
        __shared__ short hlist[HT];
        __shared__ float hx[HT], hy[HT], hz[HT], hm[HT];
        __shared__ int nlist;

        for (int i = threadIdx.x; i < HT; i += EB)
        {
            hkey[i] = -1;
            hx[i] = 0.f; hy[i] = 0.f; hz[i] = 0.f; hm[i] = 0.f;
        }
        if (threadIdx.x == 0) nlist = 0;
        __syncthreads();

        const int c = cur[blockIdx.x];
        const int n = c < cap ? c : cap;
        const int4 *cell = bins + (size_t)blockIdx.x * cap;
        for (int s = threadIdx.x; s < n; s += EB)
        {
            int4 t = cell[s];
            float H[3][3], q;
            element(t, vr, rho, mu, lam, H, q);
#define STAGE(V, FX, FY, FZ) \
    stage(hkey, hlist, &nlist, hx, hy, hz, hm, (V), (FX), (FY), (FZ), q, force, mass, nv)
            STAGE(t.y, H[0][0], H[1][0], H[2][0]);
            STAGE(t.z, H[0][1], H[1][1], H[2][1]);
            STAGE(t.w, H[0][2], H[1][2], H[2][2]);
            STAGE(t.x, -(H[0][0] + H[0][1] + H[0][2]),
                       -(H[1][0] + H[1][1] + H[1][2]),
                       -(H[2][0] + H[2][1] + H[2][2]));
#undef STAGE
        }
        __syncthreads();
        int nl = nlist;
        for (int i = threadIdx.x; i < nl; i += EB)
        {
            int j = hlist[i];
            global_add(force, mass, nv, hkey[j], hx[j], hy[j], hz[j], hm[j]);
        }
    }

    // Tetrahedra that did not fit their bin, with global atomics.
    __global__ void k_spill(const int4 *__restrict__ spill, const int *__restrict__ nspill,
                            const float4 *__restrict__ vr, float *force, float *mass,
                            int nv, float rho, float mu, float lam)
    {
        int n = *nspill;
        for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < n;
             s += gridDim.x * blockDim.x)
        {
            int4 t = spill[s];
            float H[3][3], q;
            element(t, vr, rho, mu, lam, H, q);
            global_add(force, mass, nv, t.y, H[0][0], H[1][0], H[2][0], q);
            global_add(force, mass, nv, t.z, H[0][1], H[1][1], H[2][1], q);
            global_add(force, mass, nv, t.w, H[0][2], H[1][2], H[2][2], q);
            global_add(force, mass, nv, t.x, -(H[0][0] + H[0][1] + H[0][2]),
                       -(H[1][0] + H[1][1] + H[1][2]),
                       -(H[2][0] + H[2][1] + H[2][2]), q);
        }
    }

    // Forward Euler from the state the step began with.
    __global__ void k_integrate(const float *__restrict__ px, const float *__restrict__ pv,
                                const float *__restrict__ force, const float *__restrict__ mass,
                                int n, float dt, float *ox, float *ov)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float m = mass[i];
        for (int c = 0; c < 3; ++c)
        {
            size_t o = (size_t)c * n + i;
            ox[o] = px[o] + dt * pv[o];
            ov[o] = pv[o] + dt * force[o] / m;
        }
    }

    class FemExplicit
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_v,
                   py::array_t<float, py::array::c_style> par_rest,
                   py::array_t<int, py::array::c_style> tet,
                   float rho,
                   float mu,
                   float lam,
                   float dt)
        {
            auto bx = par_x.request(), bv = par_v.request();
            auto br = par_rest.request(), bt = tet.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_verts)");
            num_verts_ = static_cast<int>(bx.shape[1]);
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_verts_)
                throw std::runtime_error("par_v must have shape (3, num_verts)");
            if (br.ndim != 2 || br.shape[0] != 3 || br.shape[1] != num_verts_)
                throw std::runtime_error("par_rest must have shape (3, num_verts)");
            if (bt.ndim != 2 || bt.shape[0] != 4)
                throw std::runtime_error("tet must have shape (4, num_tets)");
            num_tets_ = static_cast<int>(bt.shape[1]);
            rho_ = rho;
            mu_ = mu;
            lam_ = lam;
            dt_ = dt;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_v_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_rest_, sizeof(float) * 3 * num_verts_), "cudaMalloc par_rest");
            ck(cudaMalloc(&d_tet_, sizeof(int) * 4 * num_tets_), "cudaMalloc tet");
            ck(cudaMalloc(&d_o_x_, sizeof(float) * 3 * num_verts_), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_v_, sizeof(float) * 3 * num_verts_), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_v_, bv.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_rest_, br.ptr, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyHostToDevice), "H2D par_rest");
            ck(cudaMemcpy(d_tet_, bt.ptr, sizeof(int) * 4 * num_tets_,
                          cudaMemcpyHostToDevice), "H2D tet");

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
        // arrays, each of shape (3, num_verts).
        void output(py::array_t<float, py::array::c_style> o_x,
                    py::array_t<float, py::array::c_style> o_v)
        {
            auto bx = o_x.request(), bv = o_v.request();
            if (bx.ndim != 2 || bx.shape[0] != 3 || bx.shape[1] != num_verts_)
                throw std::runtime_error("o_x must have shape (3, num_verts)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != num_verts_)
                throw std::runtime_error("o_v must have shape (3, num_verts)");
            ck(cudaMemcpy(bx.ptr, d_o_x_, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(bv.ptr, d_o_v_, sizeof(float) * 3 * num_verts_,
                          cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~FemExplicit()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_v_);
            cudaFree(d_par_rest_);
            cudaFree(d_tet_);
            cudaFree(d_o_x_);
            cudaFree(d_o_v_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_verts_ = 0, num_tets_ = 0;
        float rho_ = 0.0f, mu_ = 0.0f, lam_ = 0.0f, dt_ = 0.0f;

        // Input device buffers, laid out exactly as par_x, par_v and par_rest:
        // float32, (3, num_verts), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_v_ = nullptr;
        float *d_par_rest_ = nullptr;

        // Input device buffer, laid out exactly as tet: int32, (4, num_tets),
        // row-major. compute() may overwrite it.
        int *d_tet_ = nullptr;

        // Output device buffers, laid out exactly as o_x and o_v: float32,
        // (3, num_verts), row-major. compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_verts_;
            t_ = num_tets_;

            rbits_ = 1;
            while (rbits_ < RBITS_MAX &&
                   ((long long)1 << (3 * (rbits_ + 1))) * CELLT <= t_)
                ++rbits_;
            nb_ = 1 << (3 * rbits_);
            cap_ = (t_ + nb_ - 1) / nb_ + CAPADD;

            const size_t np = (size_t)n_, nt = (size_t)t_, v3 = 3 * np * sizeof(float);
            ck(cudaMalloc(&d_force_, v3), "malloc force");
            ck(cudaMalloc(&d_mass_, np * sizeof(float)), "malloc mass");
            ck(cudaMalloc(&d_vr_, 2 * np * sizeof(float4)), "malloc vr");
            ck(cudaMalloc(&d_bins_, (size_t)nb_ * cap_ * sizeof(int4)), "malloc bins");
            ck(cudaMalloc(&d_spill_, nt * sizeof(int4)), "malloc spill");
            ck(cudaMalloc(&d_cur_, (size_t)nb_ * sizeof(int)), "malloc cur");
            ck(cudaMalloc(&d_dst_, nt * sizeof(int)), "malloc dst");
            ck(cudaMalloc(&d_bb_, 7 * sizeof(int)), "malloc bb");
        }

        void compute()
        {
            if (n_ == 0)
                return;
            const int gn = (n_ + TB - 1) / TB;
            const int gt = (t_ + TB - 1) / TB;

            k_seed<<<1, 1>>>(d_bb_);
            k_pack<<<gn, TB>>>(d_par_x_, d_par_rest_, n_, d_vr_, d_bb_);
            ck(cudaMemsetAsync(d_cur_, 0, (size_t)nb_ * sizeof(int)), "memset cur");
            ck(cudaMemsetAsync(d_bb_ + 6, 0, sizeof(int)), "memset spill count");
            ck(cudaMemsetAsync(d_force_, 0, 3ull * n_ * sizeof(float)), "memset force");
            ck(cudaMemsetAsync(d_mass_, 0, (size_t)n_ * sizeof(float)), "memset mass");
            k_bin<<<gt, TB>>>(d_tet_, d_vr_, d_bb_, t_, rbits_, cap_,
                              d_cur_, d_dst_, d_bb_ + 6);
            k_place<<<gt, TB>>>(d_tet_, d_dst_, t_, d_bins_, d_spill_);
            k_element<<<nb_, EB>>>(d_bins_, d_cur_, cap_, d_vr_, d_force_, d_mass_,
                                   n_, rho_, mu_, lam_);
            k_spill<<<256, TB>>>(d_spill_, d_bb_ + 6, d_vr_, d_force_, d_mass_,
                                 n_, rho_, mu_, lam_);
            k_integrate<<<gn, TB>>>(d_par_x_, d_par_v_, d_force_, d_mass_, n_, dt_,
                                    d_o_x_, d_o_v_);
        }

        void release()
        {
            void *ps[] = {d_force_, d_mass_, d_vr_, d_bins_, d_spill_, d_cur_, d_dst_, d_bb_};
            for (void *p : ps) if (p) cudaFree(p);
            d_force_ = d_mass_ = nullptr;
            d_vr_ = nullptr;
            d_bins_ = d_spill_ = nullptr;
            d_cur_ = d_dst_ = d_bb_ = nullptr;
        }

        int n_ = 0, t_ = 0, nb_ = 0, cap_ = 0, rbits_ = 0;
        float *d_force_ = nullptr, *d_mass_ = nullptr;
        float4 *d_vr_ = nullptr;
        int4 *d_bins_ = nullptr, *d_spill_ = nullptr;
        int *d_cur_ = nullptr, *d_dst_ = nullptr, *d_bb_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(fem_explicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one explicit finite-element elasticity step";

    py::class_<ref_impl::FemExplicit>(m, "FemExplicit")
        .def(py::init<>())
        .def("input", &ref_impl::FemExplicit::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("par_rest"), py::arg("tet"),
             py::arg("rho"), py::arg("mu"), py::arg("lam"), py::arg("dt"),
             "Input the vertex positions par_x, velocities par_v and rest "
             "positions par_rest, the tetrahedron list tet, and the density, "
             "the Lame parameters and the timestep, copy the arrays to the "
             "device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::FemExplicit::exec,
             "Run one explicit finite-element step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::FemExplicit::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
