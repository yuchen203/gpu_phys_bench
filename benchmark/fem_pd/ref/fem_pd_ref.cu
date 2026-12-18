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
    // solved by projective dynamics: alternate a local step that takes each
    // element's closest rotation with a global step that advances the vertices
    // by one accelerated Jacobi sweep of a matrix fixed for the whole step, and
    // report the positions and velocities the iteration lands on. The
    // deformation gradient, the lumped mass, the element weight, the closest
    // rotation, the sweep and its acceleration are specified in the task
    // description; this block only pins the array formats. Nothing constrains
    // how the sums are gathered onto the vertices, how the closest rotation is
    // computed, what compute() precomputes before its first iteration, or how
    // the mesh is stored internally.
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
    // tet. The scalars are the density rho, the stiffness stiff, the timestep
    // dt, the iteration count num_iters, and the three numbers that accelerate
    // the sweep: the spectral radius cheb_rho, the under-relaxation
    // factor relax, and cheb_start, the iteration at which the weighting begins.
    // The iteration count is part of the answer, not a convergence budget.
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
    // and tetrahedra sorted by their smallest renumbered vertex, so a block of
    // TB consecutive tetrahedra touches a compact set of vertices. k_rest
    // (once per step) hashes each block's vertices into shared memory and
    // gives each tetrahedron corner a compact slot id (< NMAX, or CFULL for
    // none); k_elem (once per iteration) accumulates the Jacobi sweep's
    // element terms into NREP replicated shared copies of those slots and
    // flushes one global atomic per vertex and block, falling back to global
    // atomics for corners without a slot.
    // ---------------------------------------------------------------------

    static const int TB = 128;       // threads per block of the per-tetrahedron kernels
    static const int VB = 256;       // threads per block of the per-vertex kernels
    static const int RB = 256;       // threads per block of the bounding-box reduction
    static const int RG = 512;       // blocks of the bounding-box reduction
    static const int HBITS = 8;      // log2 of k_rest's per-block hash table size
    static const int HSIZE = 1 << HBITS;
    static const int NREP = 4;       // replicated shared accumulators in k_elem
    static const int NMAX = 96;      // compact slots per block in k_elem
    static const int CFULL = 255;    // "no slot"
    static const int POLAR_FIXED = 6;     // unconditional Newton steps of the polar decomposition
    static const int POLAR_MAX = 20;      // cap on the further, scaled steps
    static const float POLAR_TOL = 1e-10f; // |change|_F^2 below which the iteration has converged


    // B = Dm^-1 of the tetrahedron's rest corners; returns the rest volume.
    __device__ __forceinline__ float restB(const float4 *__restrict__ r4, const int id[4],
                                           float B[3][3])
    {
        float R[4][3];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            float4 c = r4[id[k]];
            R[k][0] = c.x; R[k][1] = c.y; R[k][2] = c.z;
        }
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

    // C = cof(F) = det(F) F^-T; returns det(F).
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

    // Per-block shared hash table: vertex id -> two accumulators, plus the
    // list of occupied entries.
    struct Table
    {
        int *key;
        float *val;
        unsigned short *list;
        int *cnt;
    };

    __device__ __forceinline__ void tclear(Table t)
    {
        int4 *k4 = reinterpret_cast<int4 *>(t.key);
        float4 *v4 = reinterpret_cast<float4 *>(t.val);
        const int4 empty = make_int4(-1, -1, -1, -1);
        const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int i = threadIdx.x; i < HSIZE / 4; i += blockDim.x) k4[i] = empty;
        for (int i = threadIdx.x; i < 2 * HSIZE / 4; i += blockDim.x) v4[i] = zero;
        if (threadIdx.x == 0) *t.cnt = 0;
    }

    __device__ __forceinline__ int hslot(int key, Table t)
    {
        unsigned h = (unsigned)key * 2654435761u;
        int i = (int)(h >> (32 - HBITS));
#pragma unroll 1
        for (int probe = 0; probe < HSIZE; ++probe)
        {
            int cur = t.key[i];
            if (cur == key) return i;
            if (cur == -1)
            {
                int old = atomicCAS(&t.key[i], -1, key);
                if (old == -1)
                {
                    t.list[atomicAdd(t.cnt, 1)] = (unsigned short)i;
                    return i;
                }
                if (old == key) return i;
            }
            i = (i + 1) & (HSIZE - 1);
        }
        return -1;
    }

    __device__ __forceinline__ void tflush(Table t, float *out, int nv)
    {
        int n = *t.cnt;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
        {
            int s = t.list[i];
            int k = t.key[s];
            atomicAdd(&out[(size_t)k], t.val[s]);
            atomicAdd(&out[(size_t)nv + k], t.val[HSIZE + s]);
        }
    }

    // For det(F) <= 0: F <- F - 2 (F v3) v3^T, flipping the sign of the
    // smallest singular value (v3 is its right singular vector, the dominant
    // eigenvector of cof(F)^T cof(F), found by repeated squaring). The polar
    // factor of the result is U V^T with that column of U flipped, as the
    // rotation closest to F is defined. Returns false if F has rank <= 1.
    __device__ __forceinline__ bool flip_smallest(float R[3][3], const float C[3][3])
    {
        float M[3][3];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
                M[a][b] = C[0][a] * C[0][b] + C[1][a] * C[1][b] + C[2][a] * C[2][b];
        float tr = M[0][0] + M[1][1] + M[2][2];
        if (!(tr > 0.f)) return false;
#pragma unroll 1
        for (int s = 0; s < 12; ++s)
        {
            float it = 1.f / tr, N[3][3];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                    N[a][b] = (M[a][0] * M[0][b] + M[a][1] * M[1][b] + M[a][2] * M[2][b]) * it * it;
            tr = N[0][0] + N[1][1] + N[2][2];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) M[a][b] = N[a][b];
        }
        // the column with the largest diagonal entry
        float v[3];
        const int j = (M[0][0] >= M[1][1]) ? ((M[0][0] >= M[2][2]) ? 0 : 2)
                                           : ((M[1][1] >= M[2][2]) ? 1 : 2);
#pragma unroll
        for (int a = 0; a < 3; ++a) v[a] = (j == 0) ? M[a][0] : ((j == 1) ? M[a][1] : M[a][2]);
        float n = rsqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        float fv[3];
#pragma unroll
        for (int a = 0; a < 3; ++a) v[a] *= n;
#pragma unroll
        for (int a = 0; a < 3; ++a) fv[a] = R[a][0] * v[0] + R[a][1] * v[1] + R[a][2] * v[2];
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) R[a][b] -= 2.f * fv[a] * v[b];
        // rank 2 (det exactly 0): nudge along cof(F) = s1 s2 u3 v3^T, which
        // makes the determinant positive without moving the polar factor
        float nr = 0.f;
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) nr += R[a][b] * R[a][b];
        float T[3][3];
        if (!(cofactor(R, T) > 0.f))
        {
            float nc = 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) nc += C[a][b] * C[a][b];
            float e = 1e-4f * sqrtf(nr / nc);
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) R[a][b] += e * C[a][b];
        }
        return true;
    }

    // One Newton step R <- (R + R^-T) / 2 given C = cof(R), det = det(R);
    // returns |change|_F^2.
    __device__ __forceinline__ float newton_step(float R[3][3], const float C[3][3], float det)
    {
        float iv = 0.5f / det, dif = 0.f;
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b)
            {
                float d = C[a][b] * iv - 0.5f * R[a][b];
                dif += d * d;
                R[a][b] += d;
            }
        return dif;
    }

    // Rotation closest to F: the limit of the Newton iteration
    // R <- (R + R^-T) / 2 from R = F (from the flipped F if det(F) <= 0).
    // POLAR_FIXED plain steps, then, while still moving, steps scaled by
    // g = (|R^-1|_F / |R|_F)^1/2, which converge fast for badly conditioned F.
    __device__ __forceinline__ void polar(const float F[3][3], float R[3][3])
    {
#pragma unroll
        for (int a = 0; a < 3; ++a)
#pragma unroll
            for (int b = 0; b < 3; ++b) R[a][b] = F[a][b];
        float C[3][3];
        float det = cofactor(R, C);
        if (!(det > 0.f))
        {
            if (!flip_smallest(R, C))
            {
                // rank <= 1: no closest rotation singled out; take the identity
#pragma unroll
                for (int a = 0; a < 3; ++a)
#pragma unroll
                    for (int b = 0; b < 3; ++b) R[a][b] = (a == b) ? 1.f : 0.f;
                return;
            }
            det = cofactor(R, C);
        }
        float dif = newton_step(R, C, det);
#pragma unroll
        for (int s = 1; s < POLAR_FIXED; ++s)
        {
            det = cofactor(R, C);
            dif = newton_step(R, C, det);
        }
#pragma unroll 1
        for (int s = 0; s < POLAR_MAX && dif > POLAR_TOL; ++s)
        {
            det = cofactor(R, C);
            float nr = 0.f, nc = 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b) { nr += R[a][b] * R[a][b]; nc += C[a][b] * C[a][b]; }
            // R^-T = C / det, |R^-1|_F = sqrt(nc) / det
            float g = sqrtf(sqrtf(nc / nr) / fabsf(det));
            if (!(g > 0.f && g < 1e30f)) g = 1.f;
            float ka = 0.5f * g, kb = 0.5f / (g * det);
            dif = 0.f;
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
                    float r = ka * R[a][b] + kb * C[a][b];
                    float d = r - R[a][b];
                    dif += d * d;
                    R[a][b] = r;
                }
        }
    }

    // g_1..g_3 = rows of B, g_0 = -(g_1 + g_2 + g_3)
    __device__ __forceinline__ void gvecs(const float B[3][3], float g[4][3])
    {
#pragma unroll
        for (int b = 0; b < 3; ++b)
        {
            g[1][b] = B[0][b]; g[2][b] = B[1][b]; g[3][b] = B[2][b];
            g[0][b] = -(B[0][b] + B[1][b] + B[2][b]);
        }
    }


    // y = x + dt v and the rest positions as float4; clears acc.
    __global__ void k_pack(const float *__restrict__ px, const float *__restrict__ pv,
                           const float *__restrict__ pr, int n, float dt,
                           float4 *y0, float4 *r0, float *acc)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        acc[i] = 0.f; acc[(size_t)n + i] = 0.f; acc[(size_t)2 * n + i] = 0.f;
        r0[i] = make_float4(pr[i], pr[n + i], pr[2 * n + i], 0.f);
        y0[i] = make_float4(px[i] + dt * pv[i], px[n + i] + dt * pv[n + i],
                            px[2 * n + i] + dt * pv[2 * n + i], 0.f);
    }

    // Once per step, over the sorted tetrahedra: gather them (tet4), give
    // each corner its compact slot id (slot4, bcnt), and accumulate the
    // lumped mass (ms[0..n)) and sum w_t |g_k|^2 (ms[n..2n)).
    __global__ void k_rest(const int4 *__restrict__ tetR, const int *__restrict__ eperm,
                           const float4 *__restrict__ r4, int nt, int nv,
                           float rho, float stiff, float *ms, int4 *tet4,
                           uchar4 *slot4, int *bcnt)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        __shared__ __align__(16) int hkey[HSIZE];
        __shared__ __align__(16) float hval[2 * HSIZE];
        __shared__ unsigned short hlist[HSIZE];
        __shared__ unsigned short hcomp[HSIZE];
        __shared__ int hcnt;
        Table t = {hkey, hval, hlist, &hcnt};
        tclear(t);
        __syncthreads();
        int id[4], sl[4];
        if (s < nt)
        {
            int4 e = tetR[eperm[s]];
            tet4[s] = e;
            id[0] = e.x; id[1] = e.y; id[2] = e.z; id[3] = e.w;
            float B[3][3];
            float V = restB(r4, id, B);
            float g[4][3]; gvecs(B, g);
            float w = stiff * V, q = rho * V * 0.25f;
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                float gg = g[k][0] * g[k][0] + g[k][1] * g[k][1] + g[k][2] * g[k][2];
                sl[k] = hslot(id[k], t);
                if (sl[k] >= 0)
                {
                    atomicAdd(&hval[sl[k]], q);
                    atomicAdd(&hval[HSIZE + sl[k]], w * gg);
                }
                else
                {
                    atomicAdd(&ms[(size_t)id[k]], q);
                    atomicAdd(&ms[(size_t)nv + id[k]], w * gg);
                }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < *t.cnt; i += blockDim.x)
            hcomp[t.list[i]] = (unsigned short)i;
        __syncthreads();
        if (s < nt)
        {
            unsigned char c[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                int cc = (sl[k] >= 0) ? (int)hcomp[sl[k]] : CFULL;
                c[k] = (unsigned char)(cc < NMAX ? cc : CFULL);
            }
            slot4[s] = make_uchar4(c[0], c[1], c[2], c[3]);
        }
        if (threadIdx.x == 0)
            bcnt[blockIdx.x] = min(*t.cnt, NMAX);
        tflush(t, ms, nv);
    }

    // mass, diag = m / dt^2 + sum w_t |g_k|^2; clears ms for use as acc.
    __global__ void k_diag(float *ms, int n, float idt2, float *mass, float *diag)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float m = ms[i];
        mass[i] = m;
        diag[i] = m * idt2 + ms[(size_t)n + i];
        ms[i] = 0.f; ms[(size_t)n + i] = 0.f; ms[(size_t)2 * n + i] = 0.f;
    }

    // One iteration's element pass: F at X, R = polar(F), and
    // acc[i] += w_t ((R - F) g_k + |g_k|^2 X[i]) for each corner.
    __global__ __launch_bounds__(TB, 7) void k_elem(const int4 *__restrict__ tet4,
                           const uchar4 *__restrict__ slot4,
                           const int *__restrict__ bcnt,
                           const float4 *__restrict__ X,
                           const float4 *__restrict__ r4, int nt, int nv, float stiff,
                           float *acc)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        const int STR = 3 * NMAX + 8;
        const int rep = threadIdx.x & (NREP - 1);
        __shared__ __align__(16) int hvid[NMAX];
        __shared__ __align__(16) float hval[NREP * STR];
        {
            float4 *v4 = reinterpret_cast<float4 *>(hval);
            const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int i = threadIdx.x; i < NREP * STR / 4; i += blockDim.x) v4[i] = zero;
        }
        int cnt = bcnt[blockIdx.x];
        __syncthreads();
        if (s < nt)
        {
            int4 e = tet4[s];
            uchar4 cs = slot4[s];
            int id[4] = {e.x, e.y, e.z, e.w};
            int cd[4] = {cs.x, cs.y, cs.z, cs.w};
            float g[4][3], w;
            {
                float B[3][3];
                w = stiff * restB(r4, id, B);
                gvecs(B, g);
            }
            float q[4][3];
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                float4 c = X[id[k]];
                q[k][0] = c.x; q[k][1] = c.y; q[k][2] = c.z;
            }
            float F[3][3];
#pragma unroll
            for (int a = 0; a < 3; ++a)
#pragma unroll
                for (int b = 0; b < 3; ++b)
                {
                    float u = 0.f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) u += q[k][a] * g[k][b];
                    F[a][b] = u;
                }
            float R[3][3]; polar(F, R);
#pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                float gg = g[k][0] * g[k][0] + g[k][1] * g[k][1] + g[k][2] * g[k][2];
                float c[3];
#pragma unroll
                for (int a = 0; a < 3; ++a)
                {
                    float u = 0.f;
#pragma unroll
                    for (int b = 0; b < 3; ++b) u += (R[a][b] - F[a][b]) * g[k][b];
                    c[a] = w * (u + gg * q[k][a]);
                }
                int j = cd[k];
                if (j < NMAX)
                {
                    hvid[j] = id[k];
                    float *h = &hval[rep * STR + j];
                    atomicAdd(h, c[0]);
                    atomicAdd(h + NMAX, c[1]);
                    atomicAdd(h + 2 * NMAX, c[2]);
                }
                else
                {
                    atomicAdd(&acc[(size_t)id[k]], c[0]);
                    atomicAdd(&acc[(size_t)nv + id[k]], c[1]);
                    atomicAdd(&acc[(size_t)2 * nv + id[k]], c[2]);
                }
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < cnt; i += blockDim.x)
        {
            int k = hvid[i];
            float a0 = hval[i], a1 = hval[NMAX + i], a2 = hval[2 * NMAX + i];
#pragma unroll
            for (int c = 1; c < NREP; ++c)
            {
                a0 += hval[c * STR + i];
                a1 += hval[c * STR + NMAX + i];
                a2 += hval[c * STR + 2 * NMAX + i];
            }
            atomicAdd(&acc[(size_t)k], a0);
            atomicAdd(&acc[(size_t)nv + k], a1);
            atomicAdd(&acc[(size_t)2 * nv + k], a2);
        }
    }

    // Jacobi sweep, under-relaxation and Chebyshev weighting:
    // Xp <- om (Xc + relax (acc' / diag - Xc) - Xp) + Xp, with
    // acc' = acc + m y / dt^2; clears acc for the next iteration.
    __global__ void k_vert(float *__restrict__ acc, const float *__restrict__ mass,
                           const float4 *__restrict__ y, const float *__restrict__ diag,
                           const float4 *__restrict__ Xc, float4 *__restrict__ Xp,
                           int n, float idt2, float relax, float om)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float mm = mass[i], dg = diag[i];
        float4 yv = y[i], xc = Xc[i], xp = Xp[i];
        float mi = mm * idt2;
        float jx = (mi * yv.x + acc[i]) / dg;
        float jy = (mi * yv.y + acc[(size_t)n + i]) / dg;
        float jz = (mi * yv.z + acc[(size_t)2 * n + i]) / dg;
        acc[i] = 0.f; acc[(size_t)n + i] = 0.f; acc[(size_t)2 * n + i] = 0.f;
        float rx = xc.x + relax * (jx - xc.x);
        float ry = xc.y + relax * (jy - xc.y);
        float rz = xc.z + relax * (jz - xc.z);
        Xp[i] = make_float4(om * (rx - xp.x) + xp.x,
                            om * (ry - xp.y) + xp.y,
                            om * (rz - xp.z) + xp.z, 0.f);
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
    __global__ void k_bbox(const float4 *__restrict__ r4, int n, unsigned *bb)
    {
        unsigned lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, hi[3] = {0u, 0u, 0u};
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        {
            float4 p = r4[i];
            float q[3] = {p.x, p.y, p.z};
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
    __global__ void k_morton(const float4 *__restrict__ r4, int n, const unsigned *__restrict__ bb,
                             unsigned *code, int *idx)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        float4 p = r4[i];
        float q[3] = {p.x, p.y, p.z};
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

    __global__ void k_invperm(const int *__restrict__ perm, int n, int *inv)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        inv[perm[i]] = i;
    }

    // Vertex data in Morton order; X_0 = X_-1 = y.
    __global__ void k_gather(const float4 *__restrict__ y0, const float4 *__restrict__ r0,
                             const int *__restrict__ perm, int n,
                             float4 *y, float4 *r4, float4 *Xa, float4 *Xb)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        int p = perm[i];
        float4 q = y0[p];
        r4[i] = r0[p];
        y[i] = q; Xa[i] = q; Xb[i] = q;
    }

    // Renumbered tetrahedra and their sort key, the smallest vertex.
    __global__ void k_ekey(const int *__restrict__ tet, const int *__restrict__ inv,
                           int nt, unsigned *key, int *idx, int4 *tetR)
    {
        int s = blockIdx.x * blockDim.x + threadIdx.x;
        if (s >= nt) return;
        int a = inv[tet[s]], b = inv[tet[(size_t)nt + s]];
        int c = inv[tet[(size_t)2 * nt + s]], d = inv[tet[(size_t)3 * nt + s]];
        tetR[s] = make_int4(a, b, c, d);
        key[s] = (unsigned)min(min(a, b), min(c, d));
        idx[s] = s;
    }

    // Outputs in input vertex order: x and (x - x_start) / dt.
    __global__ void k_out(const float4 *__restrict__ X, const int *__restrict__ inv,
                          const float *__restrict__ px, int n, float idt,
                          float *ox, float *ov)
    {
        int o = blockIdx.x * blockDim.x + threadIdx.x;
        if (o >= n) return;
        float4 a = X[inv[o]];
        ox[o] = a.x; ox[n + o] = a.y; ox[2 * n + o] = a.z;
        ov[o] = (a.x - px[o]) * idt;
        ov[n + o] = (a.y - px[n + o]) * idt;
        ov[2 * n + o] = (a.z - px[2 * n + o]) * idt;
    }

    class FemPd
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
                   float stiff,
                   float dt,
                   int num_iters,
                   float cheb_rho,
                   float relax,
                   int cheb_start)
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
            stiff_ = stiff;
            dt_ = dt;
            num_iters_ = num_iters;
            cheb_rho_ = cheb_rho;
            relax_ = relax;
            cheb_start_ = cheb_start;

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

        ~FemPd()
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
        float rho_ = 0.0f, stiff_ = 0.0f, dt_ = 0.0f;
        int num_iters_ = 0;
        float cheb_rho_ = 0.0f, relax_ = 0.0f;
        int cheb_start_ = 0;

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
            kbits_ = 1;
            while (kbits_ < 31 && (1u << kbits_) < (unsigned)num_verts_) ++kbits_;

            const size_t np = (size_t)num_verts_, nt = (size_t)num_tets_;
            const size_t v3 = 3 * np * sizeof(float), v4 = np * sizeof(float4);
            ck(cudaMalloc(&d_acc_, v3), "malloc acc");
            ck(cudaMalloc(&d_y0_, v4), "malloc y0");
            ck(cudaMalloc(&d_r0_, v4), "malloc r0");
            ck(cudaMalloc(&d_y_, v4), "malloc y");
            ck(cudaMalloc(&d_Xa_, v4), "malloc Xa");
            ck(cudaMalloc(&d_Xb_, v4), "malloc Xb");
            ck(cudaMalloc(&d_r4_, v4), "malloc r4");
            ck(cudaMalloc(&d_mass_, np * sizeof(float)), "malloc mass");
            ck(cudaMalloc(&d_diag_, np * sizeof(float)), "malloc diag");
            ck(cudaMalloc(&d_code_, np * sizeof(unsigned)), "malloc code");
            ck(cudaMalloc(&d_code2_, np * sizeof(unsigned)), "malloc code2");
            ck(cudaMalloc(&d_idx_, np * sizeof(int)), "malloc idx");
            ck(cudaMalloc(&d_perm_, np * sizeof(int)), "malloc perm");
            ck(cudaMalloc(&d_inv_, np * sizeof(int)), "malloc inv");
            ck(cudaMalloc(&d_tetR_, nt * sizeof(int4)), "malloc tetR");
            ck(cudaMalloc(&d_tet4_, nt * sizeof(int4)), "malloc tet4");
            ck(cudaMalloc(&d_slot4_, nt * sizeof(uchar4)), "malloc slot4");
            ck(cudaMalloc(&d_bcnt_, ((nt + TB - 1) / TB) * sizeof(int)), "malloc bcnt");
            ck(cudaMalloc(&d_ekey_, nt * sizeof(unsigned)), "malloc ekey");
            ck(cudaMalloc(&d_ekey2_, nt * sizeof(unsigned)), "malloc ekey2");
            ck(cudaMalloc(&d_eidx_, nt * sizeof(int)), "malloc eidx");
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
        }

        void compute()
        {
            const int nv = num_verts_, nt = num_tets_;
            const int gv = (nv + VB - 1) / VB, gt = (nt + TB - 1) / TB;
            const float idt2 = 1.f / (dt_ * dt_);

            // Setup: Morton-renumber the vertices, sort the tetrahedra, and build
            // the slot tables, lumped mass and diag of A once for the step.
            k_pack<<<gv, VB>>>(d_par_x_, d_par_v_, d_par_rest_, nv, dt_, d_y0_, d_r0_, d_acc_);

            ck(cudaMemsetAsync(d_bb_, 0xff, 3 * sizeof(unsigned)), "bb lo");
            ck(cudaMemsetAsync(d_bb_ + 3, 0, 3 * sizeof(unsigned)), "bb hi");
            k_bbox<<<RG, RB>>>(d_r0_, nv, d_bb_);
            k_morton<<<gv, VB>>>(d_r0_, nv, d_bb_, d_code_, d_idx_);
            cub::DeviceRadixSort::SortPairs(d_cub_, cub_bytes_, d_code_, d_code2_,
                                            d_idx_, d_perm_, nv, 0, 30);
            k_invperm<<<gv, VB>>>(d_perm_, nv, d_inv_);
            k_gather<<<gv, VB>>>(d_y0_, d_r0_, d_perm_, nv, d_y_, d_r4_, d_Xa_, d_Xb_);
            k_ekey<<<gt, TB>>>(d_tet_, d_inv_, nt, d_ekey_, d_eidx_, d_tetR_);
            cub::DeviceRadixSort::SortPairs(d_cub_, cub_bytes_, d_ekey_, d_ekey2_,
                                            d_eidx_, d_eperm_, nt, 0, kbits_);

            k_rest<<<gt, TB>>>(d_tetR_, d_eperm_, d_r4_, nt, nv, rho_, stiff_,
                               d_acc_, d_tet4_, d_slot4_, d_bcnt_);
            k_diag<<<gv, VB>>>(d_acc_, nv, idt2, d_mass_, d_diag_);

            // num_iters iterations of local step + accelerated Jacobi sweep.
            const float rr = cheb_rho_ * cheb_rho_;
            float om = 1.f;
            float4 *Xc = d_Xa_, *Xp = d_Xb_;
            for (int it = 0; it < num_iters_; ++it)
            {
                if (it < cheb_start_)        om = 1.f;
                else if (it == cheb_start_)  om = 2.f / (2.f - rr);
                else                     om = 4.f / (4.f - rr * om);

                k_elem<<<gt, TB>>>(d_tet4_, d_slot4_, d_bcnt_, Xc, d_r4_, nt, nv,
                                   stiff_, d_acc_);
                k_vert<<<gv, VB>>>(d_acc_, d_mass_, d_y_, d_diag_, Xc, Xp,
                                   nv, idt2, relax_, om);
                float4 *sw = Xc; Xc = Xp; Xp = sw;
            }

            k_out<<<gv, VB>>>(Xc, d_inv_, d_par_x_, nv, 1.f / dt_, d_o_x_, d_o_v_);
        }

        void release()
        {
            for (void *p : {(void *)d_acc_,
                            (void *)d_y0_, (void *)d_r0_, (void *)d_y_,
                            (void *)d_Xa_, (void *)d_Xb_, (void *)d_r4_,
                            (void *)d_mass_, (void *)d_diag_,
                            (void *)d_code_, (void *)d_code2_, (void *)d_idx_,
                            (void *)d_perm_, (void *)d_inv_, (void *)d_tetR_,
                            (void *)d_tet4_, (void *)d_slot4_,
                            (void *)d_bcnt_, (void *)d_ekey_, (void *)d_ekey2_,
                            (void *)d_eidx_, (void *)d_eperm_, (void *)d_bb_,
                            (void *)d_cub_})
                if (p) cudaFree(p);
        }

        int kbits_ = 32;  // key bits of the tetrahedron sort
        float *d_acc_ = nullptr;
        float4 *d_y0_ = nullptr, *d_r0_ = nullptr, *d_y_ = nullptr;
        float4 *d_Xa_ = nullptr, *d_Xb_ = nullptr, *d_r4_ = nullptr;
        float *d_mass_ = nullptr, *d_diag_ = nullptr;
        int4 *d_tetR_ = nullptr, *d_tet4_ = nullptr;
        uchar4 *d_slot4_ = nullptr;
        int *d_bcnt_ = nullptr;
        unsigned *d_code_ = nullptr, *d_code2_ = nullptr, *d_ekey_ = nullptr;
        unsigned *d_ekey2_ = nullptr, *d_bb_ = nullptr;
        int *d_idx_ = nullptr, *d_perm_ = nullptr, *d_inv_ = nullptr;
        int *d_eidx_ = nullptr, *d_eperm_ = nullptr;
        void *d_cub_ = nullptr;
        size_t cub_bytes_ = 0;
    };

} // namespace ref_impl


PYBIND11_MODULE(fem_pd_ref, m)
{
    m.doc() = "pybind11 + CUDA: one implicit finite-element elasticity step solved by projective dynamics";

    py::class_<ref_impl::FemPd>(m, "FemPd")
        .def(py::init<>())
        .def("input", &ref_impl::FemPd::input,
             py::arg("par_x"), py::arg("par_v"), py::arg("par_rest"),
             py::arg("tet"), py::arg("rho"), py::arg("stiff"), py::arg("dt"),
             py::arg("num_iters"), py::arg("cheb_rho"), py::arg("relax"),
             py::arg("cheb_start"),
             "Input the vertex positions par_x, velocities par_v and rest "
             "positions par_rest, the tetrahedron list tet and the scalar "
             "parameters, copy the arrays to the device, keep the scalars, and"
             " allocate.")
        .def("exec", &ref_impl::FemPd::exec,
             "Run one implicit finite-element step on the GPU and return the GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::FemPd::output,
             py::arg("o_x"), py::arg("o_v"),
             "Output the stepped positions and velocities back into numpy arrays.");
}
