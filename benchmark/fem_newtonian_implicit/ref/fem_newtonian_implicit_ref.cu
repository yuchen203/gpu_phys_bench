#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Runs one implicit integration step of a finite-element elastic solid,
    // solved by Newton's method: drive the backward Euler residual to zero and
    // report the positions and velocities it converges to. The deformation
    // gradient, the constitutive model, the nodal forces, the lumped mass, the
    // residual, the Jacobian and the stopping criterion are specified in the
    // task description; this block only pins the array formats. Nothing
    // constrains how the forces are gathered onto the vertices, how the linear
    // system is solved, how the iteration is kept from inverting an element, or
    // how the mesh is stored internally.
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
    // tet. The scalars are the density rho, the Lame parameters mu and lam, the
    // timestep dt, and the convergence tolerance tol, which the residual must
    // fall below relative to its value at the starting point.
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

    // ---------------------------------------------------------------------
    // Layout. Vertices are renumbered along a Morton curve of the rest shape
    // and tetrahedra are sorted by their smallest renumbered vertex, so a
    // block of TB consecutive tetrahedra touches a compact set of vertices.
    // Per block, k_slots maps those vertices to up to NSLOT-1 dense shared-
    // memory slots; the force, diagonal and Jacobian-product kernels
    // accumulate into shared memory and flush one atomic per slot, falling
    // back to global atomics for vertices that did not get a slot.
    //
    // Solver. Newton on g(X) = 0 with a Jacobi-preconditioned CG inner solve
    // (relative tolerance CTOL, negative curvature stops it), globalised by
    // a backtracking line search on the incremental energy E(X) that also
    // rejects any step that inverts an element.
    // ---------------------------------------------------------------------

    static const int TB = 256;    // threads per block of the per-tetrahedron kernels
    static const int VB = 256;    // threads per block of the per-vertex kernels
    static const int RB = 256;    // threads per block of the reductions
    static const int RG = 512;    // blocks of the grid-stride reductions
    static const int HBITS = 10;  // log2 of the per-block vertex hash table size
    static const int HSIZE = 1 << HBITS;
    static const int NSLOT = 256; // shared slots per block (8-bit slot ids)
    static const int NOSLOT = NSLOT - 1;
    static const int SORT_LOW = 4;  // low key bits ignored by the tetrahedron sort
    static const float CTOL = 7e-2f;  // relative CG tolerance on |r|
    static const int MAX_NEWTON = 100;
    static const int MAX_CG = 300;
    static const int MAX_HALVINGS = 12;

    // Scalar slots in d_sc_.
    enum
    {
        S_RR0 = 1,   // |r0|^2 of the CG solve
        S_RZ = 2,    // r.z
        S_PAP = 3,   // p.Ap
        S_ALPHA = 4, // CG step length
        S_RR = 5,    // |r|^2 after the last CG step
        S_NEG = 6,   // set when CG met non-positive curvature
        S_BETA = 7,  // CG direction update
        S_PMP = 8,   // p.(M/dt^2)p of the first CG direction
        S_ITER = 9,  // CG iterations done in the current solve
        S_G2 = 10,   // |g|^2 at the last evaluated point
        S_E = 11,    // E at the last evaluated point
        S_STOP = 12, // |r|^2 at which the current CG solve stops
        S_COUNT = 13
    };

    __device__ __forceinline__ float warp_sum(float v)
    {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        return v;
    }

    // Block-reduce NV values and write each to its array at blockIdx.x.
    template <int NV>
    __device__ __forceinline__ void block_emit(float v0, float v1, float *p0, float *p1)
    {
        __shared__ float sm[NV][32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        int nw = blockDim.x >> 5;
        v0 = warp_sum(v0);
        if (NV > 1) v1 = warp_sum(v1);
        if (lane == 0)
        {
            sm[0][warp] = v0;
            if (NV > 1) sm[NV - 1][warp] = v1;
        }
        __syncthreads();
        if (warp == 0)
        {
#pragma unroll
            for (int c = 0; c < NV; ++c)
            {
                float v = (lane < nw) ? sm[c][lane] : 0.f;
                v = warp_sum(v);
                if (lane == 0) (c == 0 ? p0 : p1)[blockIdx.x] = v;
            }
        }
        __syncthreads();
    }

    // Sum of m entries of a partial array, by one block of RB threads.
    __device__ __forceinline__ float block_total(const float *__restrict__ p, int m)
    {
        float a = 0.f;
        for (int i = threadIdx.x; i < m; i += RB) a += p[i];
        __shared__ float sm[RB / 32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        a = warp_sum(a);
        if (lane == 0) sm[warp] = a;
        __syncthreads();
        float t = 0.f;
        if (threadIdx.x == 0)
            for (int i = 0; i < RB / 32; ++i) t += sm[i];
        __syncthreads();
        return t;
    }

    __device__ __forceinline__ void fetch4(const float4 *__restrict__ src,
                                           const int id[4], float q[4][3])
    {
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float4 c = src[id[k]];
            q[k][0] = c.x; q[k][1] = c.y; q[k][2] = c.z;
        }
    }

    // G = [q1-q0, q2-q0, q3-q0] * B
    __device__ __forceinline__ void grad(const float q[4][3], const float B[3][3],
                                         float G[3][3])
    {
        float D[3][3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
#pragma unroll
            for (int e = 0; e < 3; ++e) D[c][e] = q[e + 1][c] - q[0][c];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float t = 0.f;
#pragma unroll
                for (int c = 0; c < 3; ++c) t += D[a][c] * B[c][b];
                G[a][b] = t;
            }
    }

    // B = Dm^-1 of the rest corners R; returns the rest volume det(Dm)/6.
    __device__ __forceinline__ float restB(const float R[4][3], float B[3][3])
    {
        float dm[3][3];
#pragma unroll
        for (int c = 0; c < 3; ++c)
#pragma unroll
            for (int e = 0; e < 3; ++e) dm[c][e] = R[e + 1][c] - R[0][c];
        float detm = dm[0][0] * (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1])
                   - dm[0][1] * (dm[1][0] * dm[2][2] - dm[1][2] * dm[2][0])
                   + dm[0][2] * (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]);
        float inv = 1.f / detm;
        B[0][0] = (dm[1][1] * dm[2][2] - dm[1][2] * dm[2][1]) * inv;
        B[0][1] = (dm[0][2] * dm[2][1] - dm[0][1] * dm[2][2]) * inv;
        B[0][2] = (dm[0][1] * dm[1][2] - dm[0][2] * dm[1][1]) * inv;
        B[1][0] = (dm[1][2] * dm[2][0] - dm[1][0] * dm[2][2]) * inv;
        B[1][1] = (dm[0][0] * dm[2][2] - dm[0][2] * dm[2][0]) * inv;
        B[1][2] = (dm[0][2] * dm[1][0] - dm[0][0] * dm[1][2]) * inv;
        B[2][0] = (dm[1][0] * dm[2][1] - dm[1][1] * dm[2][0]) * inv;
        B[2][1] = (dm[0][1] * dm[2][0] - dm[0][0] * dm[2][1]) * inv;
        B[2][2] = (dm[0][0] * dm[1][1] - dm[0][1] * dm[1][0]) * inv;
        return detm * (1.f / 6.f);
    }

    // C = cof(F) = J F^-T; returns J = det(F).
    __device__ __forceinline__ float cofactor(const float F[3][3], float C[3][3])
    {
        C[0][0] = F[1][1] * F[2][2] - F[2][1] * F[1][2];
        C[1][0] = F[2][1] * F[0][2] - F[0][1] * F[2][2];
        C[2][0] = F[0][1] * F[1][2] - F[1][1] * F[0][2];
        C[0][1] = F[1][2] * F[2][0] - F[2][2] * F[1][0];
        C[1][1] = F[2][2] * F[0][0] - F[0][2] * F[2][0];
        C[2][1] = F[0][2] * F[1][0] - F[1][2] * F[0][0];
        C[0][2] = F[1][0] * F[2][1] - F[2][0] * F[1][1];
        C[1][2] = F[2][0] * F[0][1] - F[0][0] * F[2][1];
        C[2][2] = F[0][0] * F[1][1] - F[1][0] * F[0][1];
        return F[0][0] * C[0][0] + F[1][0] * C[1][0] + F[2][0] * C[2][0];
    }

    // Open-addressing insert/lookup of a vertex id in the block's hash table.
    __device__ __forceinline__ int hslot(int key, int *hkey)
    {
        int i = (int)(((unsigned)key * 2654435761u) >> (32 - HBITS));
#pragma unroll 1
        for (int probe = 0; probe < HSIZE; ++probe)
        {
            int cur = hkey[i];
            if (cur == key) return i;
            if (cur == -1)
            {
                int old = atomicCAS(&hkey[i], -1, key);
                if (old == -1 || old == key) return i;
            }
            i = (i + 1) & (HSIZE - 1);
        }
        return -1;
    }

    // Per block of sorted tetrahedra: gather them (tet2), find the distinct
    // vertices they touch (vlist, vcnt) and, per tetrahedron, the four 8-bit
    // slot ids (NOSLOT = no slot); and add rho vol / 4 to each corner's mass.
    __global__ void k_slots(const int4 *__restrict__ aos, const int *__restrict__ eperm,
                            const float4 *__restrict__ r4, int nt, float rho,
                            int4 *tet2, int *vcnt, int *vlist, int *slots, float *mass)
    {
        __shared__ int hkey[HSIZE];
        __shared__ int dense[HSIZE];
        __shared__ float sm[NSLOT];
        __shared__ int counter;
        for (int i = threadIdx.x; i < HSIZE; i += blockDim.x) hkey[i] = -1;
        for (int i = threadIdx.x; i < NSLOT; i += blockDim.x) sm[i] = 0.f;
        if (threadIdx.x == 0) counter = 0;
        __syncthreads();

        int s = blockIdx.x * blockDim.x + threadIdx.x;
        int raw[4] = {-1, -1, -1, -1};
        int id[4] = {0, 0, 0, 0};
        if (s < nt)
        {
            int4 t4 = aos[eperm[s]];
            tet2[s] = t4;
            id[0] = t4.x; id[1] = t4.y; id[2] = t4.z; id[3] = t4.w;
#pragma unroll
            for (int k = 0; k < 4; ++k) raw[k] = hslot(id[k], hkey);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < HSIZE; i += blockDim.x)
        {
            if (hkey[i] < 0) { dense[i] = NOSLOT; continue; }
            int d = atomicAdd(&counter, 1);
            dense[i] = (d < NOSLOT) ? d : NOSLOT;
            if (d < NOSLOT) vlist[(size_t)blockIdx.x * NSLOT + d] = hkey[i];
        }
        __syncthreads();
        const int cnt = min(counter, (int)NOSLOT);
        if (threadIdx.x == 0) vcnt[blockIdx.x] = cnt;
        if (s < nt)
        {
            int d[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = (raw[k] >= 0) ? dense[raw[k]] : NOSLOT;
            slots[s] = d[0] | (d[1] << 8) | (d[2] << 16) | (d[3] << 24);
            float R[4][3];
            fetch4(r4, id, R);
            float B[3][3];
            float q = rho * restB(R, B) * 0.25f;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                if (d[k] != NOSLOT) atomicAdd(&sm[d[k]], q);
                else atomicAdd(&mass[id[k]], q);
            }
        }
        __syncthreads();
        const int *vl = vlist + (size_t)blockIdx.x * NSLOT;
        for (int i = threadIdx.x; i < cnt; i += blockDim.x) atomicAdd(&mass[vl[i]], sm[i]);
    }

    __device__ __forceinline__ void unpack_slots(int sl, int sd[4])
    {
        sd[0] = sl & 0xFF; sd[1] = (sl >> 8) & 0xFF; sd[2] = (sl >> 16) & 0xFF;
        sd[3] = (int)((unsigned)sl >> 24);
    }

    __device__ __forceinline__ void deposit_d(int slot, int v, float c0, float c1, float c2,
                                              float *sh, float *out, int nv)
    {
        if (slot != NOSLOT)
        {
            atomicAdd(&sh[slot], c0);
            atomicAdd(&sh[NSLOT + slot], c1);
            atomicAdd(&sh[2 * NSLOT + slot], c2);
        }
        else
        {
            atomicAdd(&out[(size_t)v], c0);
            atomicAdd(&out[(size_t)nv + v], c1);
            atomicAdd(&out[(size_t)2 * nv + v], c2);
        }
    }

    __device__ __forceinline__ void flush_d(const float *sh, const int *__restrict__ vlist,
                                            int cnt, float *out, int nv)
    {
        for (int i = threadIdx.x; i < cnt; i += blockDim.x)
        {
            int v = vlist[i];
#pragma unroll
            for (int c = 0; c < 3; ++c) atomicAdd(&out[(size_t)nv * c + v], sh[NSLOT * c + i]);
        }
    }

    // Scatter the columns of V * M * B^T to i1..i3 and minus their sum to i0.
    __device__ __forceinline__ void scatter_d(const float M[3][3], const float B[3][3],
                                              float V, const int id[4], const int sd[4],
                                              float *out, int nv, float *sh)
    {
        float H[3][3];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float t = 0.f;
#pragma unroll
                for (int c = 0; c < 3; ++c) t += M[a][c] * B[b][c];
                H[a][b] = V * t;
            }
#pragma unroll
        for (int b = 0; b < 3; ++b)
            deposit_d(sd[b + 1], id[b + 1], H[0][b], H[1][b], H[2][b], sh, out, nv);
        deposit_d(sd[0], id[0], -(H[0][0] + H[0][1] + H[0][2]),
                                -(H[1][0] + H[1][1] + H[1][2]),
                                -(H[2][0] + H[2][1] + H[2][2]), sh, out, nv);
    }

    // Unpack the inputs in Morton order: x0, y = X = x + dt v, rest; and the
    // inverse permutation.
    __global__ void k_pack(const float *__restrict__ px, const float *__restrict__ pv,
                           const float *__restrict__ pr, const int *__restrict__ perm,
                           int n, float dt, float4 *x0, float4 *y, float4 *X, float4 *r4,
                           int *inv)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int o = perm[i];
        inv[o] = i;
        float ax = px[o], ay = px[n + o], az = px[2 * n + o];
        float vx = pv[o], vy = pv[n + o], vz = pv[2 * n + o];
        x0[i] = make_float4(ax, ay, az, 0.f);
        r4[i] = make_float4(pr[o], pr[n + o], pr[2 * n + o], 0.f);
        float4 g = make_float4(ax + dt * vx, ay + dt * vy, az + dt * vz, 0.f);
        y[i] = g;
        X[i] = g;
    }

    // Inertia part of g: m (X - y) / dt^2.
    __global__ void k_seed_g(const float4 *__restrict__ X, const float4 *__restrict__ y,
                             const float *__restrict__ mass, int n, float idt2, float *g)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 a = X[i], b = y[i];
        float k = mass[i] * idt2;
        g[i] = k * (a.x - b.x);
        g[n + i] = k * (a.y - b.y);
        g[2 * n + i] = k * (a.z - b.z);
    }

    // Elastic part of g (minus the forces) and each block's elastic energy.
    // An element with J <= 0 contributes NaN, so the step is rejected.
    __global__ void k_force(const int4 *__restrict__ tet, const float4 *__restrict__ X,
                            const float4 *__restrict__ r4,
                            const int *__restrict__ slots, const int *__restrict__ vlist,
                            const int *__restrict__ vcnt,
                            int nt, int nv, float mu, float lam, float *g, float *pen)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float sh[3 * NSLOT];
        const int *vl = vlist + (size_t)blockIdx.x * NSLOT;
        const int cnt = vcnt[blockIdx.x];
        for (int i = threadIdx.x; i < 3 * NSLOT; i += blockDim.x) sh[i] = 0.f;
        __syncthreads();
        float en = 0.f;
        if (s < nt)
        {
            int4 t4 = tet[s];
            int id[4] = {t4.x, t4.y, t4.z, t4.w};
            int sd[4]; unpack_slots(slots[s], sd);
            float q[4][3];
            fetch4(r4, id, q);
            float B[3][3]; float Vol = restB(q, B);
            fetch4(X, id, q);
            float F[3][3]; grad(q, B, F);
            float C[3][3]; float J = cofactor(F, C);
            float lg = __logf(J);
            float iJ = 1.f / J;
            float I1 = 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) I1 += F[a][b] * F[a][b];
            en = (J > 0.f) ? Vol * (0.5f * mu * (I1 - 3.f) - mu * lg + 0.5f * lam * lg * lg)
                           : __int_as_float(0x7fc00000);

            float k = (lam * lg - mu) * iJ;
            float P[3][3];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) P[a][b] = mu * F[a][b] + k * C[a][b];
            scatter_d(P, B, Vol, id, sd, g, nv, sh);
        }
        __syncthreads();
        flush_d(sh, vl, cnt, g, nv);
        block_emit<1>(en, 0.f, pen, nullptr);
    }

    // Per-block |g|^2 and inertia energy m |X - y|^2 / (2 dt^2).
    __global__ void k_norm_energy(const float *__restrict__ g, const float4 *__restrict__ X,
                                  const float4 *__restrict__ y, const float *__restrict__ mass,
                                  int n, float idt2, float *pg, float *pe)
    {
        float acc = 0.f, e = 0.f;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float x = g[i], yy = g[n + i], z = g[2 * n + i];
            acc += x * x + yy * yy + z * z;
            float4 a = X[i], b = y[i];
            float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            e += mass[i] * (dx * dx + dy * dy + dz * dz);
        }
        block_emit<2>(acc, 0.5f * idt2 * e, pg, pe);
    }

    __global__ void k_fin_resid(const float *__restrict__ pg, const float *__restrict__ pe,
                                int m, const float *__restrict__ pen, int ne, float *sc)
    {
        float a = block_total(pg, m);
        float b = block_total(pe, m);
        float c = block_total(pen, ne);
        if (threadIdx.x == 0) { sc[S_G2] = a; sc[S_E] = b + c; }
    }

    // Diagonal 3x3 blocks' diagonals of the elastic Jacobian (Jacobi preconditioner).
    __global__ void k_diag(const int4 *__restrict__ tet, const float4 *__restrict__ X,
                           const float4 *__restrict__ r4,
                           const int *__restrict__ slots, const int *__restrict__ vlist,
                           const int *__restrict__ vcnt,
                           int nt, int nv, float mu, float lam, float *dg)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float sh[3 * NSLOT];
        const int *vl = vlist + (size_t)blockIdx.x * NSLOT;
        const int cnt = vcnt[blockIdx.x];
        for (int i = threadIdx.x; i < 3 * NSLOT; i += blockDim.x) sh[i] = 0.f;
        __syncthreads();
        if (s < nt)
        {
            int4 t4 = tet[s];
            int id[4] = {t4.x, t4.y, t4.z, t4.w};
            int sd[4]; unpack_slots(slots[s], sd);
            float q[4][3];
            fetch4(r4, id, q);
            float B[3][3]; float Vol = restB(q, B);
            fetch4(X, id, q);
            float F[3][3]; grad(q, B, F);
            float C[3][3]; float J = cofactor(F, C);
            float iJ = 1.f / J;
            float c2 = Vol * (mu + lam * (1.f - __logf(J)));
            float vmu = Vol * mu;
            float N[4][3];
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                N[1][b] = B[0][b]; N[2][b] = B[1][b]; N[3][b] = B[2][b];
                N[0][b] = -(B[0][b] + B[1][b] + B[2][b]);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                float n0 = N[k][0], n1 = N[k][1], n2 = N[k][2];
                float nn = vmu * (n0 * n0 + n1 * n1 + n2 * n2);
                float c[3];
#pragma unroll
                for (int a = 0; a < 3; ++a)
                {
                    float qa = (C[a][0] * n0 + C[a][1] * n1 + C[a][2] * n2) * iJ;
                    c[a] = nn + c2 * qa * qa;
                }
                deposit_d(sd[k], id[k], c[0], c[1], c[2], sh, dg, nv);
            }
        }
        __syncthreads();
        flush_d(sh, vl, cnt, dg, nv);
    }

    // Jacobi preconditioner 1 / (m/dt^2 + diag), floored at the mass term.
    __global__ void k_pre(const float *__restrict__ dg, const float *__restrict__ mass,
                          int n, float idt2, float4 *pre)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float m = mass[i] * idt2;
        float axx = m + dg[i], ayy = m + dg[n + i], azz = m + dg[2 * n + i];
        pre[i] = make_float4(1.f / fmaxf(axx, m), 1.f / fmaxf(ayy, m),
                             1.f / fmaxf(azz, m), 0.f);
    }

    // ap += elastic part of Jg * w (ap arrives holding the mass part).
    __global__ void k_kmul(const int4 *__restrict__ tet, const float4 *__restrict__ X,
                           const float4 *__restrict__ r4, const float4 *__restrict__ w,
                           const int *__restrict__ slots, const int *__restrict__ vlist,
                           const int *__restrict__ vcnt,
                           int nt, int nv, float mu, float lam, float *ap)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ float sh[3 * NSLOT];
        const int *vl = vlist + (size_t)blockIdx.x * NSLOT;
        const int cnt = vcnt[blockIdx.x];
        for (int i = threadIdx.x; i < 3 * NSLOT; i += blockDim.x) sh[i] = 0.f;
        __syncthreads();
        if (s < nt)
        {
            int4 t4 = tet[s];
            int id[4] = {t4.x, t4.y, t4.z, t4.w};
            int sd[4]; unpack_slots(slots[s], sd);
            float q[4][3];
            fetch4(r4, id, q);
            float B[3][3]; float Vol = restB(q, B);

            // G = F^-T, coef = mu - lam log J
            float G[3][3], coef;
            {
                fetch4(X, id, q);
                float F[3][3]; grad(q, B, F);
                float C[3][3]; float J = cofactor(F, C);
                float iJ = 1.f / J;
#pragma unroll
                for (int a = 0; a < 3; ++a)
#pragma unroll
                    for (int b = 0; b < 3; ++b) G[a][b] = C[a][b] * iJ;
                coef = mu - lam * __logf(J);
            }
            fetch4(w, id, q);
            float dF[3][3]; grad(q, B, dF);

            // trace(F^-1 dF)
            float tr = 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) tr += G[a][b] * dF[a][b];

            // T = F^-T dF^T F^-T
            float T1[3][3], T[3][3];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
                    float t = 0.f;
#pragma unroll
                    for (int c = 0; c < 3; ++c) t += dF[c][a] * G[c][b];
                    T1[a][b] = t;
                }
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
                    float t = 0.f;
#pragma unroll
                    for (int c = 0; c < 3; ++c) t += G[a][c] * T1[c][b];
                    T[a][b] = t;
                }

            float lt = lam * tr;
            float dP[3][3];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                    dP[a][b] = mu * dF[a][b] + coef * T[a][b] + lt * G[a][b];
            scatter_d(dP, B, Vol, id, sd, ap, nv, sh);
        }
        __syncthreads();
        flush_d(sh, vl, cnt, ap, nv);
    }

    __global__ void k_dot_ps(const float4 *__restrict__ a, const float *__restrict__ b,
                             int n, float *part)
    {
        float acc = 0.f;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float4 u = a[i];
            acc += u.x * b[i] + u.y * b[n + i] + u.z * b[2 * n + i];
        }
        block_emit<1>(acc, 0.f, part, nullptr);
    }

    // alpha = rz / pAp. On non-positive curvature CG stops (S_NEG); if that
    // happens on the first direction, the step falls back to the preconditioned
    // steepest-descent step rz / p.(M/dt^2)p.
    __global__ void k_alpha(const float *__restrict__ pe, int ne, float *sc)
    {
        const bool first = sc[S_ITER] == 0.f;
        float t = block_total(pe, ne);
        if (threadIdx.x == 0)
        {
            sc[S_PAP] = t;
            float rz = sc[S_RZ];
            float al;
            if (sc[S_NEG] != 0.f) al = 0.f;
            else if (t > 0.f) al = rz / t;
            else
            {
                sc[S_NEG] = 1.f;
                al = (first && sc[S_PMP] > 0.f) ? rz / sc[S_PMP] : 0.f;
            }
            sc[S_ALPHA] = al;
        }
    }

    // Start of a CG solve: |r0|^2, rz, the stopping threshold (eta |r0|)^2
    // and the first direction's p.(M/dt^2)p from the partials of k_cg_init.
    __global__ void k_cg_start(const float *__restrict__ p1, const float *__restrict__ p2,
                               const float *__restrict__ pm, int m, float eta, float *sc)
    {
        float a = block_total(p1, m);
        float b = block_total(p2, m);
        float c = block_total(pm, m);
        if (threadIdx.x == 0)
        {
            sc[S_RR0] = a;
            sc[S_RR] = a;
            sc[S_RZ] = b;
            sc[S_PMP] = c;
            sc[S_NEG] = 0.f;
            sc[S_ITER] = 0.f;
            sc[S_STOP] = eta * eta * a;
        }
    }

    // End of a CG iteration: rr, rz from the partials, beta = rz_new / rz_old,
    // and whether the loop goes on (the graph's while condition).
    __global__ void k_beta(const float *__restrict__ p1, const float *__restrict__ p2,
                           int m, float *sc, cudaGraphConditionalHandle cond)
    {
        float a = block_total(p1, m);
        float b = block_total(p2, m);
        if (threadIdx.x == 0)
        {
            float old = sc[S_RZ];
            sc[S_RR] = a;
            sc[S_RZ] = b;
            sc[S_BETA] = (old != 0.f) ? (b / old) : 0.f;
            float it = sc[S_ITER] + 1.f;
            sc[S_ITER] = it;
            bool more = sc[S_NEG] == 0.f && a > sc[S_STOP] && it < (float)MAX_CG;
            cudaGraphSetConditional(cond, more ? 1u : 0u);
        }
    }

    __global__ void k_cg_step(float4 *w, float4 *r, const float4 *__restrict__ p,
                              const float *__restrict__ ap, const float4 *__restrict__ pre,
                              const float *__restrict__ sc, int n, float *p_rr, float *p_rz)
    {
        float arr = 0.f, arz = 0.f;
        float al = sc[S_ALPHA];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float4 pv = p[i], wv = w[i], rv = r[i];
            w[i] = make_float4(wv.x + al * pv.x, wv.y + al * pv.y, wv.z + al * pv.z, 0.f);
            float rx = rv.x - al * ap[i];
            float ry = rv.y - al * ap[n + i];
            float rz = rv.z - al * ap[2 * n + i];
            r[i] = make_float4(rx, ry, rz, 0.f);
            float4 a = pre[i];
            arr += rx * rx + ry * ry + rz * rz;
            arz += rx * a.x * rx + ry * a.y * ry + rz * a.z * rz;
        }
        block_emit<2>(arr, arz, p_rr, p_rz);
    }

    // p = z + beta p (from the second iteration on); ap = (m/dt^2) p, to which k_kmul adds the elastic part.
    __global__ void k_cg_dir(float4 *p, const float4 *__restrict__ r,
                             const float4 *__restrict__ pre, const float *__restrict__ mass,
                             const float *__restrict__ sc, int n, float idt2, float *ap)
    {
        if (sc[S_ITER] == 0.f) return;  // the first direction comes from k_cg_init
        float be = sc[S_BETA];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float4 rv = r[i], pv = p[i], a = pre[i];
            float px = a.x * rv.x + be * pv.x;
            float py = a.y * rv.y + be * pv.y;
            float pz = a.z * rv.z + be * pv.z;
            p[i] = make_float4(px, py, pz, 0.f);
            float k = mass[i] * idt2;
            ap[i] = k * px; ap[n + i] = k * py; ap[2 * n + i] = k * pz;
        }
    }

    // r = -g, w = 0, p = M^-1 r, ap = (m/dt^2) p; partials of |r|^2, r.z and p.(M/dt^2)p.
    __global__ void k_cg_init(float4 *r, float4 *p, float4 *w, const float *__restrict__ g,
                              const float4 *__restrict__ pre, const float *__restrict__ mass,
                              int n, float idt2, float *ap,
                              float *p_rr, float *p_rz, float *p_m)
    {
        float arr = 0.f, arz = 0.f, am = 0.f;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float gx = g[i], gy = g[n + i], gz = g[2 * n + i];
            r[i] = make_float4(-gx, -gy, -gz, 0.f);
            w[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a = pre[i];
            float px = -a.x * gx, py = -a.y * gy, pz = -a.z * gz;
            p[i] = make_float4(px, py, pz, 0.f);
            float k = mass[i] * idt2;
            ap[i] = k * px; ap[n + i] = k * py; ap[2 * n + i] = k * pz;
            arr += gx * gx + gy * gy + gz * gz;
            arz += -(gx * px + gy * py + gz * pz);
            am += k * (px * px + py * py + pz * pz);
        }
        block_emit<2>(arr, arz, p_rr, p_rz);
        block_emit<1>(am, 0.f, p_m, nullptr);
    }

    // Xt = X + a w
    __global__ void k_trial(const float4 *__restrict__ X, const float4 *__restrict__ w,
                            float a, int n, float4 *Xt)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 u = X[i], v = w[i];
        Xt[i] = make_float4(u.x + a * v.x, u.y + a * v.y, u.z + a * v.z, 0.f);
    }

    // Order-preserving float <-> unsigned map for atomic min/max.
    __device__ __forceinline__ unsigned ford(float f)
    {
        unsigned i = __float_as_uint(f);
        return (i & 0x80000000u) ? ~i : (i | 0x80000000u);
    }
    __device__ __forceinline__ float funord(unsigned u)
    {
        unsigned i = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
        return __uint_as_float(i);
    }

    // Bounding box of the rest shape (bb[0..2] = lo, bb[3..5] = hi, ford-encoded).
    __global__ void k_bbox(const float *__restrict__ pr, int n, unsigned *bb)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float q[3] = {pr[i], pr[n + i], pr[2 * n + i]};
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                unsigned u = ford(q[c]);
                lo[c] = min(lo[c], u); hi[c] = max(hi[c], u);
            }
        }
        __shared__ unsigned sl[3][RB / 32], sh[3][RB / 32];
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            unsigned a = lo[c], b = hi[c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
            {
                a = min(a, __shfl_down_sync(0xffffffffu, a, off));
                b = max(b, __shfl_down_sync(0xffffffffu, b, off));
            }
            if (lane == 0) { sl[c][warp] = a; sh[c][warp] = b; }
        }
        __syncthreads();
        if (warp == 0)
        {
#pragma unroll
            for (int c = 0; c < 3; ++c)
            {
                unsigned a = (lane < RB / 32) ? sl[c][lane] : 0xffffffffu;
                unsigned b = (lane < RB / 32) ? sh[c][lane] : 0u;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                {
                    a = min(a, __shfl_down_sync(0xffffffffu, a, off));
                    b = max(b, __shfl_down_sync(0xffffffffu, b, off));
                }
                if (lane == 0) { atomicMin(&bb[c], a); atomicMax(&bb[3 + c], b); }
            }
        }
    }

    __device__ __forceinline__ unsigned expand3(unsigned v)
    {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    }

    // 30-bit Morton code of each rest position within the bounding box.
    __global__ void k_morton(const float *__restrict__ pr, int n, const unsigned *__restrict__ bb,
                             unsigned *code, int *idx)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float q[3] = {pr[i], pr[n + i], pr[2 * n + i]};
        unsigned m = 0;
#pragma unroll
        for (int c = 0; c < 3; ++c)
        {
            float lo = funord(bb[c]), hi = funord(bb[3 + c]);
            float t = (q[c] - lo) / fmaxf(hi - lo, 1e-30f);
            unsigned v = (unsigned)fminf(fmaxf(t * 1024.f, 0.f), 1023.f);
            m |= expand3(v) << (2 - c);
        }
        code[i] = m; idx[i] = i;
    }

    // Renumbered tetrahedra (AoS) and their sort key, the smallest vertex.
    __global__ void k_ekey(const int *__restrict__ tet, const int *__restrict__ inv,
                           int nt, unsigned *key, int *idx, int4 *aos)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= nt) return;
        int a = inv[tet[s]], b = inv[tet[(size_t)nt + s]];
        int c = inv[tet[(size_t)2 * nt + s]], d = inv[tet[(size_t)3 * nt + s]];
        key[s] = (unsigned)min(min(a, b), min(c, d));
        idx[s] = s;
        aos[s] = make_int4(a, b, c, d);
    }

    // Outputs in input vertex order: X and (X - x) / dt.
    __global__ void k_out_perm(const float4 *__restrict__ X, const float4 *__restrict__ x0,
                               const int *__restrict__ inv, int n, float idt, float *ox, float *ov)
    {
        int o = blockIdx.x * blockDim.x + threadIdx.x;
        if (o >= n) return;
        int i = inv[o];
        float4 a = X[i], b = x0[i];
        ox[o] = a.x; ox[n + o] = a.y; ox[2 * n + o] = a.z;
        ov[o] = (a.x - b.x) * idt;
        ov[n + o] = (a.y - b.y) * idt;
        ov[2 * n + o] = (a.z - b.z) * idt;
    }

    class FemNewtonianImplicit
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
                   float dt,
                   float tol)
        {
            auto bx = par_x.request(), bv = par_v.request();
            auto br = par_rest.request(), bt = tet.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_verts)");
            if (bv.ndim != 2 || bv.shape[0] != 3 || bv.shape[1] != bx.shape[1])
                throw std::runtime_error("par_v must have shape (3, num_verts)");
            if (br.ndim != 2 || br.shape[0] != 3 || br.shape[1] != bx.shape[1])
                throw std::runtime_error("par_rest must have shape (3, num_verts)");
            if (bt.ndim != 2 || bt.shape[0] != 4)
                throw std::runtime_error("tet must have shape (4, num_tets)");
            num_verts_ = static_cast<int>(bx.shape[1]);
            num_tets_ = static_cast<int>(bt.shape[1]);
            rho_ = rho;
            mu_ = mu;
            lam_ = lam;
            dt_ = dt;
            tol_ = tol;

            const size_t vbytes = sizeof(float) * 3 * num_verts_;
            const size_t tbytes = sizeof(int) * 4 * num_tets_;
            ck(cudaMalloc(&d_par_x_, vbytes), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_v_, vbytes), "cudaMalloc par_v");
            ck(cudaMalloc(&d_par_rest_, vbytes), "cudaMalloc par_rest");
            ck(cudaMalloc(&d_tet_, tbytes), "cudaMalloc tet");
            ck(cudaMalloc(&d_o_x_, vbytes), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_v_, vbytes), "cudaMalloc o_v");
            ck(cudaMemcpy(d_par_x_, bx.ptr, vbytes, cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_v_, bv.ptr, vbytes, cudaMemcpyHostToDevice), "H2D par_v");
            ck(cudaMemcpy(d_par_rest_, br.ptr, vbytes, cudaMemcpyHostToDevice), "H2D par_rest");
            ck(cudaMemcpy(d_tet_, bt.ptr, tbytes, cudaMemcpyHostToDevice), "H2D tet");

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
            const size_t bytes = sizeof(float) * 3 * num_verts_;
            ck(cudaMemcpy(bx.ptr, d_o_x_, bytes, cudaMemcpyDeviceToHost), "D2H o_x");
            ck(cudaMemcpy(bv.ptr, d_o_v_, bytes, cudaMemcpyDeviceToHost), "D2H o_v");
        }

        ~FemNewtonianImplicit()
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
        float rho_ = 0.0f, mu_ = 0.0f, lam_ = 0.0f;
        float dt_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as the input arrays,
        // row-major. compute() may overwrite them.
        // par_x, par_v and par_rest: float32, (3, num_verts).
        float *d_par_x_ = nullptr;
        float *d_par_v_ = nullptr;
        float *d_par_rest_ = nullptr;
        // tet: int32, (4, num_tets); rows 0/1/2/3 = i0/i1/i2/i3.
        int *d_tet_ = nullptr;

        // Output device buffers, laid out exactly as o_x and o_v: float32,
        // (3, num_verts), row-major. compute() writes the result here.
        float *d_o_x_ = nullptr;
        float *d_o_v_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            const size_t np = (size_t)num_verts_, nt = (size_t)num_tets_;
            const size_t v3 = 3 * np * sizeof(float), v4 = np * sizeof(float4);
            const size_t nb = (nt + TB - 1) / TB;
            ck(cudaMalloc(&d_x0_, v4), "malloc x0");
            ck(cudaMalloc(&d_y_, v4), "malloc y");
            ck(cudaMalloc(&d_X_, v4), "malloc X");
            ck(cudaMalloc(&d_Xt_, v4), "malloc Xt");
            ck(cudaMalloc(&d_r4_, v4), "malloc r4");
            ck(cudaMalloc(&d_g_, v3), "malloc g");
            ck(cudaMalloc(&d_r_, v4), "malloc r");
            ck(cudaMalloc(&d_p_, v4), "malloc p");
            ck(cudaMalloc(&d_ap_, v3), "malloc ap");
            ck(cudaMalloc(&d_w_, v4), "malloc w");
            ck(cudaMalloc(&d_mass_, np * sizeof(float)), "malloc mass");
            ck(cudaMalloc(&d_pre_, v4), "malloc pre");
            ck(cudaMalloc(&d_dg_, v3), "malloc diag");
            ck(cudaMalloc(&d_tet2_, nt * sizeof(int4)), "malloc tet2");
            ck(cudaMalloc(&d_slot_, nt * sizeof(int)), "malloc slots");
            ck(cudaMalloc(&d_vlist_, nb * NSLOT * sizeof(int)), "malloc vlist");
            ck(cudaMalloc(&d_vcnt_, nb * sizeof(int)), "malloc vcnt");
            ck(cudaMalloc(&d_code_, np * sizeof(unsigned)), "malloc code");
            ck(cudaMalloc(&d_code2_, np * sizeof(unsigned)), "malloc code2");
            ck(cudaMalloc(&d_idx_, np * sizeof(int)), "malloc idx");
            ck(cudaMalloc(&d_perm_, np * sizeof(int)), "malloc perm");
            ck(cudaMalloc(&d_inv_, np * sizeof(int)), "malloc inv");
            ck(cudaMalloc(&d_ekey_, nt * sizeof(unsigned)), "malloc ekey");
            ck(cudaMalloc(&d_ekey2_, nt * sizeof(unsigned)), "malloc ekey2");
            ck(cudaMalloc(&d_eidx_, nt * sizeof(int)), "malloc eidx");
            ck(cudaMalloc(&d_aos_, nt * sizeof(int4)), "malloc aos");
            ck(cudaMalloc(&d_eperm_, nt * sizeof(int)), "malloc eperm");
            ck(cudaMalloc(&d_bb_, 6 * sizeof(unsigned)), "malloc bb");
            // size queries only: with a null buffer cub launches nothing
            size_t b1 = 0, b2 = 0;
            cub::DeviceRadixSort::SortPairs(nullptr, b1, (const unsigned *)nullptr,
                                            (unsigned *)nullptr, (const int *)nullptr,
                                            (int *)nullptr, num_verts_);
            cub::DeviceRadixSort::SortPairs(nullptr, b2, (const unsigned *)nullptr,
                                            (unsigned *)nullptr, (const int *)nullptr,
                                            (int *)nullptr, num_tets_);
            cub_bytes_ = b1 > b2 ? b1 : b2;
            ck(cudaMalloc(&d_cub_, cub_bytes_), "malloc cub temp");
            ck(cudaMalloc(&d_part1_, RG * sizeof(float)), "malloc part1");
            ck(cudaMalloc(&d_part2_, RG * sizeof(float)), "malloc part2");
            ck(cudaMalloc(&d_partm_, RG * sizeof(float)), "malloc partm");
            ck(cudaMalloc(&d_pen_, (nb > 0 ? nb : 1) * sizeof(float)), "malloc pen");
            ck(cudaMalloc(&d_sc_, S_COUNT * sizeof(float)), "malloc scalars");
            ck(cudaMallocHost(&h_sc_, 4 * sizeof(float)), "malloc host scalars");
        }

        void compute()
        {
            if (!st_) ck(cudaStreamCreate(&st_), "create stream");
            const int nv = num_verts_, nt = num_tets_;
            const int gv = (nv + VB - 1) / VB, gt = (nt + TB - 1) / TB;
            const float idt2 = 1.f / (dt_ * dt_);

            // Setup: unpack, Morton-renumber the vertices, sort the tetrahedra,
            // lumped masses, per-block slot tables.
            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned), st_), "bb lo");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 3 * sizeof(unsigned), st_), "bb hi");
            k_bbox<<<RG, RB, 0, st_>>>(d_par_rest_, nv, d_bb_);
            k_morton<<<gv, VB, 0, st_>>>(d_par_rest_, nv, d_bb_, d_code_, d_idx_);
            ck(cub::DeviceRadixSort::SortPairs(d_cub_, cub_bytes_, d_code_, d_code2_,
                                               d_idx_, d_perm_, nv, 0, 30, st_), "sort verts");
            k_pack<<<gv, VB, 0, st_>>>(d_par_x_, d_par_v_, d_par_rest_, d_perm_, nv, dt_,
                                       d_x0_, d_y_, d_X_, d_r4_, d_inv_);
            k_ekey<<<gt, TB, 0, st_>>>(d_tet_, d_inv_, nt, d_ekey_, d_eidx_, d_aos_);
            ck(cub::DeviceRadixSort::SortPairs(d_cub_, cub_bytes_, d_ekey_, d_ekey2_,
                                               d_eidx_, d_eperm_, nt, SORT_LOW,
                                               key_bits(nv), st_), "sort tets");
            ck(cudaMemsetAsync(d_mass_, 0, (size_t)nv * sizeof(float), st_), "clear mass");
            k_slots<<<gt, TB, 0, st_>>>(d_aos_, d_eperm_, d_r4_, nt, rho_, d_tet2_, d_vcnt_,
                                        d_vlist_, d_slot_, d_mass_);

            // Newton, from X = y, until |g(X)| <= tol |g(y)|.
            residual(d_X_);
            float gcur = sqrtf(h_sc_[0]), ecur = h_sc_[1];
            const float target = tol_ * gcur;
            for (int it = 0; it < MAX_NEWTON && gcur > target; ++it)
            {
                ck(cudaMemsetAsync(d_dg_, 0, 3 * (size_t)nv * sizeof(float), st_), "clear diag");
                k_diag<<<gt, TB, 0, st_>>>(d_tet2_, d_X_, d_r4_, d_slot_, d_vlist_, d_vcnt_,
                                           nt, nv, mu_, lam_, d_dg_);
                k_pre<<<gv, VB, 0, st_>>>(d_dg_, d_mass_, nv, idt2, d_pre_);
                // Inexact Newton: the new residual is about the CG residual, so
                // the solve need not go further than the target requires.
                cg(fmaxf(CTOL, 0.5f * target / gcur));

                // Backtracking: accept X + a w once it is finite (no element
                // inverted) and lowers the energy or the residual.
                bool accepted = false;
                float a = 1.f;
                for (int h = 0; h <= MAX_HALVINGS; ++h, a *= 0.5f)
                {
                    k_trial<<<gv, VB, 0, st_>>>(d_X_, d_w_, a, nv, d_Xt_);
                    residual(d_Xt_);
                    const float gn = sqrtf(h_sc_[0]), en = h_sc_[1];
                    if (!std::isfinite(gn) || !std::isfinite(en)) continue;
                    if (en <= ecur || gn < gcur || h == MAX_HALVINGS)
                    {
                        gcur = gn; ecur = en; accepted = true;
                        break;
                    }
                }
                if (!accepted) break;
                ck(cudaMemcpyAsync(d_X_, d_Xt_, (size_t)nv * sizeof(float4),
                                   cudaMemcpyDeviceToDevice, st_), "X = Xt");
            }

            k_out_perm<<<gv, VB, 0, st_>>>(d_X_, d_x0_, d_inv_, nv, 1.f / dt_, d_o_x_, d_o_v_);
            ck(cudaGetLastError(), "compute");
        }

        void release()
        {
            for (void **p : {(void **)&d_x0_, (void **)&d_y_, (void **)&d_X_, (void **)&d_Xt_,
                             (void **)&d_r4_, (void **)&d_g_,
                             (void **)&d_r_, (void **)&d_p_, (void **)&d_ap_, (void **)&d_w_,
                             (void **)&d_mass_, (void **)&d_pre_, (void **)&d_dg_,
                             (void **)&d_tet2_, (void **)&d_slot_, (void **)&d_vlist_,
                             (void **)&d_vcnt_, (void **)&d_code_, (void **)&d_code2_,
                             (void **)&d_idx_, (void **)&d_perm_, (void **)&d_inv_,
                             (void **)&d_ekey_, (void **)&d_ekey2_, (void **)&d_eidx_,
                             (void **)&d_aos_, (void **)&d_eperm_, (void **)&d_bb_,
                             (void **)&d_cub_, (void **)&d_part1_, (void **)&d_part2_,
                             (void **)&d_partm_, (void **)&d_pen_, (void **)&d_sc_})
            {
                if (*p) { cudaFree(*p); *p = nullptr; }
            }
            if (h_sc_) { cudaFreeHost(h_sc_); h_sc_ = nullptr; }
            if (gexec_) { cudaGraphExecDestroy(gexec_); gexec_ = nullptr; }
            if (st_) { cudaStreamDestroy(st_); st_ = nullptr; }
        }

        // g(X) into d_g_; h_sc_[0] = |g|^2, h_sc_[1] = E(X).
        void residual(const float4 *X)
        {
            const int nv = num_verts_, nt = num_tets_;
            const int gv = (nv + VB - 1) / VB, gt = (nt + TB - 1) / TB;
            const float idt2 = 1.f / (dt_ * dt_);
            k_seed_g<<<gv, VB, 0, st_>>>(X, d_y_, d_mass_, nv, idt2, d_g_);
            k_force<<<gt, TB, 0, st_>>>(d_tet2_, X, d_r4_, d_slot_, d_vlist_, d_vcnt_,
                                        nt, nv, mu_, lam_, d_g_, d_pen_);
            k_norm_energy<<<RG, RB, 0, st_>>>(d_g_, X, d_y_, d_mass_, nv, idt2,
                                              d_part1_, d_part2_);
            k_fin_resid<<<1, RB, 0, st_>>>(d_part1_, d_part2_, RG, d_pen_, gt, d_sc_);
            ck(cudaMemcpyAsync(h_sc_, d_sc_ + S_G2, 2 * sizeof(float), cudaMemcpyDeviceToHost,
                               st_), "D2H residual");
            ck(cudaStreamSynchronize(st_), "sync residual");
        }

        // Preconditioned CG on Jg w = -g into d_w_, to |r| <= eta |r0|. The
        // iterations run in a graph's device-side while loop.
        void cg(float eta)
        {
            const int nv = num_verts_, nt = num_tets_;
            const int gt = (nt + TB - 1) / TB;
            const float idt2 = 1.f / (dt_ * dt_);
            if (!gexec_)
            {
                cudaGraph_t g = nullptr;
                ck(cudaGraphCreate(&g, 0), "graph create");
                cudaGraphConditionalHandle cond;
                ck(cudaGraphConditionalHandleCreate(&cond, g, 1, cudaGraphCondAssignDefault),
                   "conditional handle");
                cudaGraphNodeParams np = {};
                np.type = cudaGraphNodeTypeConditional;
                np.conditional.handle = cond;
                np.conditional.type = cudaGraphCondTypeWhile;
                np.conditional.size = 1;
                cudaGraphNode_t node;
                ck(cudaGraphAddNode(&node, g, nullptr, 0, &np), "while node");
                cudaGraph_t body = np.conditional.phGraph_out[0];
                ck(cudaStreamBeginCaptureToGraph(st_, body, nullptr, nullptr, 0,
                                                 cudaStreamCaptureModeThreadLocal), "capture");
                k_cg_dir<<<RG, RB, 0, st_>>>(d_p_, d_r_, d_pre_, d_mass_, d_sc_, nv, idt2, d_ap_);
                k_kmul<<<gt, TB, 0, st_>>>(d_tet2_, d_X_, d_r4_, d_p_, d_slot_, d_vlist_,
                                           d_vcnt_, nt, nv, mu_, lam_, d_ap_);
                k_dot_ps<<<RG, RB, 0, st_>>>(d_p_, d_ap_, nv, d_part1_);
                k_alpha<<<1, RB, 0, st_>>>(d_part1_, RG, d_sc_);
                k_cg_step<<<RG, RB, 0, st_>>>(d_w_, d_r_, d_p_, d_ap_, d_pre_, d_sc_, nv,
                                              d_part1_, d_part2_);
                k_beta<<<1, RB, 0, st_>>>(d_part1_, d_part2_, RG, d_sc_, cond);
                ck(cudaStreamEndCapture(st_, &body), "end capture");
                ck(cudaGraphInstantiate(&gexec_, g, nullptr, nullptr, 0), "instantiate");
                cudaGraphDestroy(g);
            }
            k_cg_init<<<RG, RB, 0, st_>>>(d_r_, d_p_, d_w_, d_g_, d_pre_, d_mass_, nv, idt2,
                                          d_ap_, d_part1_, d_part2_, d_partm_);
            k_cg_start<<<1, RB, 0, st_>>>(d_part1_, d_part2_, d_partm_, RG, eta, d_sc_);
            ck(cudaGraphLaunch(gexec_, st_), "graph launch");
        }

        static int key_bits(int n)
        {
            int b = 0;
            while ((1u << b) < (unsigned)n && b < 32) ++b;
            return b;
        }

        float4 *d_x0_ = nullptr, *d_y_ = nullptr, *d_X_ = nullptr, *d_Xt_ = nullptr;
        float4 *d_r4_ = nullptr;
        float *d_g_ = nullptr, *d_ap_ = nullptr, *d_dg_ = nullptr, *d_mass_ = nullptr;
        float4 *d_r_ = nullptr, *d_p_ = nullptr, *d_w_ = nullptr, *d_pre_ = nullptr;
        int4 *d_tet2_ = nullptr, *d_aos_ = nullptr;
        int *d_slot_ = nullptr, *d_vlist_ = nullptr, *d_vcnt_ = nullptr;
        unsigned *d_code_ = nullptr, *d_code2_ = nullptr, *d_ekey_ = nullptr;
        unsigned *d_ekey2_ = nullptr, *d_bb_ = nullptr;
        int *d_idx_ = nullptr, *d_perm_ = nullptr, *d_inv_ = nullptr;
        int *d_eidx_ = nullptr, *d_eperm_ = nullptr;
        void *d_cub_ = nullptr;
        size_t cub_bytes_ = 0;
        float *d_part1_ = nullptr, *d_part2_ = nullptr, *d_partm_ = nullptr, *d_pen_ = nullptr;
        float *d_sc_ = nullptr, *h_sc_ = nullptr;
        cudaStream_t st_ = nullptr;
        cudaGraphExec_t gexec_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(fem_newtonian_implicit_ref, m)
{
    m.doc() = "pybind11 + CUDA: one implicit finite-element elasticity step solved by Newton's method";

    py::class_<ref_impl::FemNewtonianImplicit>(m, "FemNewtonianImplicit")
        .def(py::init<>())
        .def("input", &ref_impl::FemNewtonianImplicit::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("par_rest"),
             py::arg("tet"), py::arg("rho"), py::arg("mu"), py::arg("lam"),
             py::arg("dt"), py::arg("tol"),
             "Input the vertex positions par_x, velocities par_v and rest "
             "positions par_rest, the tetrahedron list tet and the scalar "
             "parameters, copy the arrays to the device, keep the scalars, and"
             " allocate.")
        .def("exec", &ref_impl::FemNewtonianImplicit::exec,
             "Run one implicit finite-element step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::FemNewtonianImplicit::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
