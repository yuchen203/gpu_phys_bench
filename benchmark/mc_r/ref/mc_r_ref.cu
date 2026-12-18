#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace ref_impl
{

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

// Reference solver: each MacCormack advection is two passes per component (the forward
// semi-Lagrangian step into a scratch field, then the backward step, the correction and the
// limiter, with the no-flux zeros); each projection is a conjugate-gradient solve
// preconditioned by one geometric-multigrid V-cycle with damped-Jacobi smoothing, the
// preconditioned residual kept off the null space by subtracting its mean.

__device__ __forceinline__ float clampf(float v, float lo, float hi)
{
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float sample3(const float *__restrict__ f,
                                         int nx, int ny, int nz,
                                         float x, float y, float z)
{
    x = clampf(x, 1e-4f, (float)(nx - 1) - 1e-4f);
    y = clampf(y, 1e-4f, (float)(ny - 1) - 1e-4f);
    z = clampf(z, 1e-4f, (float)(nz - 1) - 1e-4f);
    int i = (int)x, j = (int)y, k = (int)z;
    float fx = x - (float)i, fy = y - (float)j, fz = z - (float)k;
    const float *b = f + ((size_t)i * ny + j) * nz + k;
    size_t sy = (size_t)nz, sx = (size_t)ny * nz;
    float c000 = b[0], c001 = b[1], c010 = b[sy], c011 = b[sy + 1];
    float c100 = b[sx], c101 = b[sx + 1], c110 = b[sx + sy], c111 = b[sx + sy + 1];
    float e00 = fmaf(fz, c001 - c000, c000);
    float e01 = fmaf(fz, c011 - c010, c010);
    float e10 = fmaf(fz, c101 - c100, c100);
    float e11 = fmaf(fz, c111 - c110, c110);
    float f0 = fmaf(fy, e01 - e00, e00);
    float f1 = fmaf(fy, e11 - e10, e10);
    return fmaf(fx, f1 - f0, f0);
}

__device__ __forceinline__ float sample3mm(const float *__restrict__ f,
                                           int nx, int ny, int nz,
                                           float x, float y, float z,
                                           float *lo, float *hi)
{
    x = clampf(x, 1e-4f, (float)(nx - 1) - 1e-4f);
    y = clampf(y, 1e-4f, (float)(ny - 1) - 1e-4f);
    z = clampf(z, 1e-4f, (float)(nz - 1) - 1e-4f);
    int i = (int)x, j = (int)y, k = (int)z;
    float fx = x - (float)i, fy = y - (float)j, fz = z - (float)k;
    const float *b = f + ((size_t)i * ny + j) * nz + k;
    size_t sy = (size_t)nz, sx = (size_t)ny * nz;
    float c000 = b[0], c001 = b[1], c010 = b[sy], c011 = b[sy + 1];
    float c100 = b[sx], c101 = b[sx + 1], c110 = b[sx + sy], c111 = b[sx + sy + 1];
    float mn = fminf(fminf(fminf(c000, c001), fminf(c010, c011)),
                     fminf(fminf(c100, c101), fminf(c110, c111)));
    float mx = fmaxf(fmaxf(fmaxf(c000, c001), fmaxf(c010, c011)),
                     fmaxf(fmaxf(c100, c101), fmaxf(c110, c111)));
    *lo = mn;
    *hi = mx;
    float e00 = fmaf(fz, c001 - c000, c000);
    float e01 = fmaf(fz, c011 - c010, c010);
    float e10 = fmaf(fz, c101 - c100, c100);
    float e11 = fmaf(fz, c111 - c110, c110);
    float f0 = fmaf(fy, e01 - e00, e00);
    float f1 = fmaf(fy, e11 - e10, e10);
    return fmaf(fx, f1 - f0, f0);
}

struct Vel
{
    const float *x, *y, *z;
    int rx, ry, rz;
};

__device__ __forceinline__ void sampleVel(const Vel &v, float px, float py, float pz,
                                          float &ox, float &oy, float &oz)
{
    ox = sample3(v.x, v.rx + 1, v.ry, v.rz, px, py - 0.5f, pz - 0.5f);
    oy = sample3(v.y, v.rx, v.ry + 1, v.rz, px - 0.5f, py, pz - 0.5f);
    oz = sample3(v.z, v.rx, v.ry, v.rz + 1, px - 0.5f, py - 0.5f, pz);
}

template <int C>
__global__ void adv_pass1(const float *__restrict__ q,
                          const float *__restrict__ vx,
                          const float *__restrict__ vy,
                          const float *__restrict__ vz,
                          float *__restrict__ phat,
                          int rx, int ry, int rz, float c)
{
    const int nx = rx + (C == 0), ny = ry + (C == 1), nz = rz + (C == 2);
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (k >= nz || j >= ny || i >= nx) return;

    const float ox = (C == 0) ? 0.0f : 0.5f;
    const float oy = (C == 1) ? 0.0f : 0.5f;
    const float oz = (C == 2) ? 0.0f : 0.5f;
    float px = (float)i + ox, py = (float)j + oy, pz = (float)k + oz;

    Vel v{vx, vy, vz, rx, ry, rz};
    float a1, b1, c1, a2, b2, c2;
    sampleVel(v, px, py, pz, a1, b1, c1);
    sampleVel(v, px - 0.5f * c * a1, py - 0.5f * c * b1, pz - 0.5f * c * c1, a2, b2, c2);
    float bx = px - c * a2, by = py - c * b2, bz = pz - c * c2;

    phat[((size_t)i * ny + j) * nz + k] =
        sample3(q, nx, ny, nz, bx - ox, by - oy, bz - oz);
}

template <int C>
__global__ void adv_pass2(const float *__restrict__ q,
                          const float *__restrict__ phat,
                          const float *__restrict__ vx,
                          const float *__restrict__ vy,
                          const float *__restrict__ vz,
                          const unsigned char *__restrict__ wmask,
                          float *__restrict__ out,
                          int rx, int ry, int rz, float c)
{
    const int nx = rx + (C == 0), ny = ry + (C == 1), nz = rz + (C == 2);
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (k >= nz || j >= ny || i >= nx) return;
    size_t idx = ((size_t)i * ny + j) * nz + k;

    const float ox = (C == 0) ? 0.0f : 0.5f;
    const float oy = (C == 1) ? 0.0f : 0.5f;
    const float oz = (C == 2) ? 0.0f : 0.5f;
    float px = (float)i + ox, py = (float)j + oy, pz = (float)k + oz;

    if (!wmask[idx]) { out[idx] = 0.0f; return; }

    Vel v{vx, vy, vz, rx, ry, rz};
    float a1, b1, c1, a2, b2, c2;
    sampleVel(v, px, py, pz, a1, b1, c1);

    sampleVel(v, px + 0.5f * c * a1, py + 0.5f * c * b1, pz + 0.5f * c * c1, a2, b2, c2);
    float fx = px + c * a2, fy = py + c * b2, fz = pz + c * c2;
    float ptilde = sample3(phat, nx, ny, nz, fx - ox, fy - oy, fz - oz);

    sampleVel(v, px - 0.5f * c * a1, py - 0.5f * c * b1, pz - 0.5f * c * c1, a2, b2, c2);
    float bx = px - c * a2, by = py - c * b2, bz = pz - c * c2;
    float lo, hi;
    sample3mm(q, nx, ny, nz, bx - ox, by - oy, bz - oz, &lo, &hi);

    float ph = phat[idx];
    float pn = ph + 0.5f * (q[idx] - ptilde);
    if (pn < lo || pn > hi) pn = ph;
    out[idx] = pn;
}

__device__ __forceinline__ float applyA(const float *__restrict__ q,
                                        const float *__restrict__ wx,
                                        const float *__restrict__ wy,
                                        const float *__restrict__ wz,
                                        const unsigned char *__restrict__ simple,
                                        int nx, int ny, int nz,
                                        int i, int j, int k, size_t idx, float &diag)
{
    const size_t sx = (size_t)ny * nz, sy = (size_t)nz;
    float qc = q[idx];
    if (simple[idx] & 2) {
        diag = 6.0f;
        return 6.0f * qc - (q[idx - 1] + q[idx + 1] + q[idx - sy] + q[idx + sy] +
                            q[idx - sx] + q[idx + sx]);
    }
    float s = 0.0f, acc = 0.0f, w;
    size_t ix = ((size_t)i * ny + j) * nz + k;
    w = wx[ix];            if (w > 0.0f) { s += w; acc = fmaf(w, q[idx - sx], acc); }
    w = wx[ix + sx];       if (w > 0.0f) { s += w; acc = fmaf(w, q[idx + sx], acc); }
    size_t iy = ((size_t)i * (ny + 1) + j) * nz + k;
    w = wy[iy];            if (w > 0.0f) { s += w; acc = fmaf(w, q[idx - sy], acc); }
    w = wy[iy + sy];       if (w > 0.0f) { s += w; acc = fmaf(w, q[idx + sy], acc); }
    size_t iz = ((size_t)i * ny + j) * (nz + 1) + k;
    w = wz[iz];            if (w > 0.0f) { s += w; acc = fmaf(w, q[idx - 1], acc); }
    w = wz[iz + 1];        if (w > 0.0f) { s += w; acc = fmaf(w, q[idx + 1], acc); }
    diag = s;
    return s * qc - acc;
}

__global__ void build_diag(const float *__restrict__ wx, const float *__restrict__ wy,
                           const float *__restrict__ wz, float *__restrict__ idiag,
                           unsigned char *__restrict__ simple, int *__restrict__ cnt,
                           int nx, int ny, int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    size_t idx = ((size_t)i * ny + j) * nz + k;
    size_t ix = ((size_t)i * ny + j) * nz + k;
    size_t iy = ((size_t)i * (ny + 1) + j) * nz + k;
    size_t iz = ((size_t)i * ny + j) * (nz + 1) + k;
    float a = wx[ix], b = wx[ix + (size_t)ny * nz];
    float cc = wy[iy], d = wy[iy + nz];
    float e = wz[iz], f = wz[iz + 1];
    float s = a + b + cc + d + e + f;
    idiag[idx] = (s > 0.0f) ? 1.0f / s : 0.0f;
    bool sm = (a == 1.0f && b == 1.0f && cc == 1.0f && d == 1.0f && e == 1.0f && f == 1.0f);
    simple[idx] = (unsigned char)((s > 0.0f ? 1 : 0) | (sm ? 2 : 0));
    if (s > 0.0f) atomicAdd(cnt, 1);
}

__global__ void build_mask_k(const float *__restrict__ w, unsigned char *__restrict__ m,
                             size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) m[i] = (w[i] > 0.0f) ? 1 : 0;
}

__global__ void mark_nbr_k(unsigned char *__restrict__ simple, int nx, int ny, int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    size_t idx = ((size_t)i * ny + j) * nz + k;
    unsigned char fl = simple[idx];
    if (!(fl & 2)) return;
    const size_t sy = (size_t)nz, sx = (size_t)ny * nz;
    unsigned char a = simple[idx - 1] & simple[idx + 1] & simple[idx - sy] &
                      simple[idx + sy] & simple[idx - sx] & simple[idx + sx];
    if (a & 2) simple[idx] = fl | 4;
}

__global__ void jac0_res_k(const float *__restrict__ r, const float *__restrict__ idiag,
                           const float *__restrict__ wx, const float *__restrict__ wy,
                           const float *__restrict__ wz,
                           const unsigned char *__restrict__ simple,
                           float *__restrict__ e, float *__restrict__ t,
                           int nx, int ny, int nz, float omega)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    size_t idx = ((size_t)i * ny + j) * nz + k;
    const size_t sy = (size_t)nz, sx = (size_t)ny * nz;
    unsigned char fl = simple[idx];
    float rc = r[idx];
    if (fl & 4) {
        const float w6 = omega * (1.0f / 6.0f);
        e[idx] = w6 * rc;
        float sum = (r[idx - 1] + r[idx + 1]) + (r[idx - sy] + r[idx + sy]) +
                    (r[idx - sx] + r[idx + sx]);
        t[idx] = rc - w6 * (6.0f * rc - sum);
        return;
    }
    float ec = omega * idiag[idx] * rc;
    e[idx] = ec;
    if (!(fl & 1)) { t[idx] = rc; return; }
    float s = 0.0f, acc = 0.0f, w;
    size_t ix = ((size_t)i * ny + j) * nz + k;
    w = wx[ix];      if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx - sx] * r[idx - sx], acc); }
    w = wx[ix + sx]; if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx + sx] * r[idx + sx], acc); }
    size_t iy = ((size_t)i * (ny + 1) + j) * nz + k;
    w = wy[iy];      if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx - sy] * r[idx - sy], acc); }
    w = wy[iy + sy]; if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx + sy] * r[idx + sy], acc); }
    size_t iz = ((size_t)i * ny + j) * (nz + 1) + k;
    w = wz[iz];      if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx - 1] * r[idx - 1], acc); }
    w = wz[iz + 1];  if (w > 0.0f) { s += w; acc = fmaf(w, omega * idiag[idx + 1] * r[idx + 1], acc); }
    t[idx] = rc - (s * ec - acc);
}

// Slots of the solver's device scalars.
enum { S_RZ = 0, S_RZOLD, S_PAP, S_RR, S_ALPHA, S_BETA, S_SUMZ, S_MEAN, S_NSLOT };

__device__ __forceinline__ int blockFlat()
{
    return blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
}

__device__ __forceinline__ void blockStore2(float a, float b, float *part,
                                            int slot, int stride)
{
    __shared__ float sa[256], sb[256];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    sa[tid] = a;
    sb[tid] = b;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) { sa[tid] += sa[tid + o]; sb[tid] += sb[tid + o]; }
        __syncthreads();
    }
    if (tid == 0) { part[slot] = sa[0]; part[slot + stride] = sb[0]; }
}

__device__ __forceinline__ void blockStore(float v, float *part, int slot)
{
    __shared__ float sm[256];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (tid < o) sm[tid] += sm[tid + o];
        __syncthreads();
    }
    if (tid == 0) part[slot] = sm[0];
}

// b = -D (the negated weighted divergence), r = b, and the per-block partial sums of b . b.
__global__ void divergence_k(const float *__restrict__ ux, const float *__restrict__ uy,
                             const float *__restrict__ uz, const float *__restrict__ wx,
                             const float *__restrict__ wy, const float *__restrict__ wz,
                             const unsigned char *__restrict__ simple,
                             float *__restrict__ b, float *__restrict__ r,
                             float *__restrict__ part, int nx, int ny, int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    float bb = 0.0f;
    if (k < nz && j < ny) {
        size_t idx = ((size_t)i * ny + j) * nz + k;
        size_t iy = ((size_t)i * (ny + 1) + j) * nz + k;
        size_t iz = ((size_t)i * ny + j) * (nz + 1) + k;
        size_t sx = (size_t)ny * nz;
        float d;
        if (simple[idx] & 2) {
            d = (ux[idx + sx] - ux[idx]) + (uy[iy + nz] - uy[iy]) + (uz[iz + 1] - uz[iz]);
        } else {
            d = wx[idx + sx] * ux[idx + sx] - wx[idx] * ux[idx];
            d += wy[iy + nz] * uy[iy + nz] - wy[iy] * uy[iy];
            d += wz[iz + 1] * uz[iz + 1] - wz[iz] * uz[iz];
        }
        b[idx] = -d;
        r[idx] = -d;
        bb = d * d;
    }
    blockStore(bb, part, blockFlat());
}

// The correction u -= grad q on every open face of component C (the mask is zero on the
// box's sides, so every open face has a cell on both sides). With REFLECT, u is left
// untouched and the step's stage 3 is fused in: v = u - grad q (the projection) and
// u <- 2 v - u.
template <int C, bool REFLECT>
__global__ void correct_k(float *__restrict__ u, float *__restrict__ v,
                          const unsigned char *__restrict__ m, const float *__restrict__ q,
                          int rx, int ry, int rz)
{
    const int ny = ry + (C == 1), nz = rz + (C == 2);
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    const size_t f = ((size_t)i * ny + j) * nz + k;
    float dq = 0.0f;
    if (m[f]) {
        const size_t c = ((size_t)i * ry + j) * rz + k;
        const size_t st = (C == 0) ? (size_t)ry * rz : ((C == 1) ? (size_t)rz : 1);
        dq = q[c] - q[c - st];
    }
    if (REFLECT) {
        const float uv = u[f];
        v[f] = uv - dq;
        u[f] = uv - 2.0f * dq;
    } else if (dq != 0.0f) {
        u[f] -= dq;
    }
}

// The PCG direction update fused into the matrix-vector product: p_new = z - mean + beta p
// (the mean of z over the unknowns taken out, so the iterate stays off the null space) is
// formed at the cell and at its six neighbours, written, and multiplied by A; the per-block
// partial sums of p_new . A p_new come out as well. With q given, the previous iteration's
// deferred update q += alpha p (alpha still in its slot) is applied here too.
__device__ __forceinline__ float pnew(const float *__restrict__ z, const float *__restrict__ p,
                                      const unsigned char *__restrict__ simple, size_t n,
                                      float mean, float beta)
{
    const float m = (simple[n] & 1) ? mean : 0.0f;
    return fmaf(beta, p[n], z[n] - m);
}

__global__ void pmatvec_k(const float *__restrict__ z, const float *__restrict__ pold,
                          float *__restrict__ pout, float *__restrict__ q, const float *__restrict__ wx,
                          const float *__restrict__ wy, const float *__restrict__ wz,
                          const unsigned char *__restrict__ simple, const float *__restrict__ s,
                          float *__restrict__ ap, float *__restrict__ part, int nx, int ny,
                          int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    float d = 0.0f;
    if (k < nz && j < ny) {
        const float mean = s[S_MEAN], beta = s[S_BETA];
        const size_t idx = ((size_t)i * ny + j) * nz + k;
        const size_t sx = (size_t)ny * nz, sy = (size_t)nz;
        const unsigned char fl = simple[idx];
        if (q != nullptr) q[idx] = fmaf(s[S_ALPHA], pold[idx], q[idx]);
        const float pc = pnew(z, pold, simple, idx, mean, beta);
        pout[idx] = pc;
        float v;
        if (fl & 2) {
            v = 6.0f * pc - (pnew(z, pold, simple, idx - 1, mean, beta) +
                             pnew(z, pold, simple, idx + 1, mean, beta) +
                             pnew(z, pold, simple, idx - sy, mean, beta) +
                             pnew(z, pold, simple, idx + sy, mean, beta) +
                             pnew(z, pold, simple, idx - sx, mean, beta) +
                             pnew(z, pold, simple, idx + sx, mean, beta));
        } else {
            float sw = 0.0f, acc = 0.0f, w;
            w = wx[idx];      if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx - sx, mean, beta), acc); }
            w = wx[idx + sx]; if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx + sx, mean, beta), acc); }
            size_t iy = ((size_t)i * (ny + 1) + j) * nz + k;
            w = wy[iy];       if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx - sy, mean, beta), acc); }
            w = wy[iy + sy];  if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx + sy, mean, beta), acc); }
            size_t iz = ((size_t)i * ny + j) * (nz + 1) + k;
            w = wz[iz];       if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx - 1, mean, beta), acc); }
            w = wz[iz + 1];   if (w > 0.0f) { sw += w; acc = fmaf(w, pnew(z, pold, simple, idx + 1, mean, beta), acc); }
            v = sw * pc - acc;
        }
        ap[idx] = v;
        d = pc * v;
    }
    blockStore(d, part, blockFlat());
}

// The true residual r = b - A q and the per-block partial sums of r . r.
__global__ void true_residual_k(const float *__restrict__ q, const float *__restrict__ b,
                                const float *__restrict__ wx, const float *__restrict__ wy,
                                const float *__restrict__ wz,
                                const unsigned char *__restrict__ simple,
                                float *__restrict__ r, float *__restrict__ part, int nx,
                                int ny, int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    float d = 0.0f;
    if (k < nz && j < ny) {
        size_t idx = ((size_t)i * ny + j) * nz + k;
        float dg;
        float v = b[idx] - applyA(q, wx, wy, wz, simple, nx, ny, nz, i, j, k, idx, dg);
        r[idx] = v;
        d = v * v;
    }
    blockStore(d, part, blockFlat());
}

template <bool RED>
__global__ void jacobi_k(const float *__restrict__ e, const float *__restrict__ r,
                         const float *__restrict__ wx,
                         const float *__restrict__ wy, const float *__restrict__ wz,
                         const unsigned char *__restrict__ simple, float *__restrict__ t,
                         float *__restrict__ part, int nx, int ny, int nz, float omega)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    float zr = 0.0f, zs = 0.0f;
    if (k < nz && j < ny) {
        size_t idx = ((size_t)i * ny + j) * nz + k;
        float dg;
        float ae = applyA(e, wx, wy, wz, simple, nx, ny, nz, i, j, k, idx, dg);
        float id = (dg > 0.0f) ? (1.0f / dg) : 0.0f;
        float rv = r[idx];
        float zv = fmaf(omega * id, rv - ae, e[idx]);
        t[idx] = zv;
        if (RED) { zr = zv * rv; zs = zv; }
    }
    if (RED)
        blockStore2(zr, zs, part, blockFlat(), gridDim.x * gridDim.y * gridDim.z);
}

__global__ void jacobi0_k(const float *__restrict__ r, const float *__restrict__ idiag,
                          const unsigned char *__restrict__ simple,
                          float *__restrict__ t, size_t n, float omega)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned char fl = simple[i];
    float id = (fl & 2) ? (1.0f / 6.0f) : ((fl & 1) ? idiag[i] : 0.0f);
    t[i] = omega * id * r[i];
}

__global__ void residual_k(const float *__restrict__ e, const float *__restrict__ r,
                           const float *__restrict__ wx, const float *__restrict__ wy,
                           const float *__restrict__ wz,
                           const unsigned char *__restrict__ simple, float *__restrict__ t,
                           int nx, int ny, int nz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= nz || j >= ny) return;
    size_t idx = ((size_t)i * ny + j) * nz + k;
    float dg;
    float ae = applyA(e, wx, wy, wz, simple, nx, ny, nz, i, j, k, idx, dg);
    t[idx] = r[idx] - ae;
}

__device__ __forceinline__ void rweights(int I, int Nc, int *ii, float *ww)
{
    ii[0] = 2 * I - 1; ww[0] = 0.25f;
    ii[1] = 2 * I;     ww[1] = 0.75f;
    ii[2] = 2 * I + 1; ww[2] = 0.75f;
    ii[3] = 2 * I + 2; ww[3] = 0.25f;
    if (I == 0)      { ii[0] = 0;          ww[0] = 0.0f; ww[1] = 1.0f; }
    if (I == Nc - 1) { ii[3] = 2 * Nc - 1; ww[3] = 0.0f; ww[2] = 1.0f; }
}

__global__ void restrict_k(const float *__restrict__ rf, float *__restrict__ rc,
                           int cnx, int cny, int cnz)
{
    int K = blockIdx.x * blockDim.x + threadIdx.x;
    int J = blockIdx.y * blockDim.y + threadIdx.y;
    int I = blockIdx.z;
    if (K >= cnz || J >= cny) return;
    int fny = 2 * cny, fnz = 2 * cnz;
    int ai[4], bi[4], ci[4];
    float aw[4], bw[4], cw[4];
    rweights(I, cnx, ai, aw);
    rweights(J, cny, bi, bw);
    rweights(K, cnz, ci, cw);
    float s = 0.0f;
#pragma unroll
    for (int a = 0; a < 4; ++a) {
        if (aw[a] == 0.0f) continue;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (bw[b] == 0.0f) continue;
            float wab = aw[a] * bw[b];
            const float *base = rf + ((size_t)ai[a] * fny + bi[b]) * fnz;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (cw[c] == 0.0f) continue;
                s = fmaf(wab * cw[c], base[ci[c]], s);
            }
        }
    }
    rc[((size_t)I * cny + J) * cnz + K] = 0.5f * s;
}

__global__ void prolong_k(const float *__restrict__ ec, float *__restrict__ ef,
                          int fnx, int fny, int fnz, int cnx, int cny, int cnz)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.z;
    if (k >= fnz || j >= fny) return;

    int I = i >> 1, J = j >> 1, K = k >> 1;
    int i0, i1, j0, j1, k0, k1;
    float wi0, wi1, wj0, wj1, wk0, wk1;
    if (i & 1) { i0 = I; wi0 = 0.75f; i1 = min(I + 1, cnx - 1); wi1 = 0.25f; }
    else       { i0 = I; wi0 = 0.75f; i1 = max(I - 1, 0);       wi1 = 0.25f; }
    if (j & 1) { j0 = J; wj0 = 0.75f; j1 = min(J + 1, cny - 1); wj1 = 0.25f; }
    else       { j0 = J; wj0 = 0.75f; j1 = max(J - 1, 0);       wj1 = 0.25f; }
    if (k & 1) { k0 = K; wk0 = 0.75f; k1 = min(K + 1, cnz - 1); wk1 = 0.25f; }
    else       { k0 = K; wk0 = 0.75f; k1 = max(K - 1, 0);       wk1 = 0.25f; }

    int ii[2] = {i0, i1}, jj[2] = {j0, j1}, kk[2] = {k0, k1};
    float wi[2] = {wi0, wi1}, wj[2] = {wj0, wj1}, wk[2] = {wk0, wk1};
    float s = 0.0f;
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            float wab = wi[a] * wj[b];
            const float *base = ec + ((size_t)ii[a] * cny + jj[b]) * cnz;
#pragma unroll
            for (int c = 0; c < 2; ++c)
                s = fmaf(wab * wk[c], base[kk[c]], s);
        }
    ef[((size_t)i * fny + j) * fnz + k] += s;
}

__global__ void coarsen_wx(const float *__restrict__ wf, float *__restrict__ wc,
                           int cnx, int cny, int cnz)
{
    int K = blockIdx.x * blockDim.x + threadIdx.x;
    int J = blockIdx.y * blockDim.y + threadIdx.y;
    int I = blockIdx.z;
    if (K >= cnz || J >= cny) return;
    int fny = cny * 2, fnz = cnz * 2;
    const float *b = wf + ((size_t)(2 * I) * fny + 2 * J) * fnz + 2 * K;
    float v = 0.25f * (b[0] + b[1] + b[fnz] + b[fnz + 1]);
    wc[((size_t)I * cny + J) * cnz + K] = v;
}

__global__ void coarsen_wy(const float *__restrict__ wf, float *__restrict__ wc,
                           int cnx, int cny, int cnz)
{
    int K = blockIdx.x * blockDim.x + threadIdx.x;
    int J = blockIdx.y * blockDim.y + threadIdx.y;
    int I = blockIdx.z;
    if (K >= cnz || J >= cny) return;
    int fny = (cny - 1) * 2 + 1, fnz = cnz * 2;
    const float *b = wf + ((size_t)(2 * I) * fny + 2 * J) * fnz + 2 * K;
    size_t sx = (size_t)fny * fnz;
    float v = 0.25f * (b[0] + b[1] + b[sx] + b[sx + 1]);
    wc[((size_t)I * cny + J) * cnz + K] = v;
}

__global__ void coarsen_wz(const float *__restrict__ wf, float *__restrict__ wc,
                           int cnx, int cny, int cnz)
{
    int K = blockIdx.x * blockDim.x + threadIdx.x;
    int J = blockIdx.y * blockDim.y + threadIdx.y;
    int I = blockIdx.z;
    if (K >= cnz || J >= cny) return;
    int fny = cny * 2, fnz = (cnz - 1) * 2 + 1;
    const float *b = wf + ((size_t)(2 * I) * fny + 2 * J) * fnz + 2 * K;
    size_t sx = (size_t)fny * fnz, sy = (size_t)fnz;
    float v = 0.25f * (b[0] + b[sy] + b[sx] + b[sx + sy]);
    wc[((size_t)I * cny + J) * cnz + K] = v;
}

constexpr int RED_BLOCKS = 512, RED_THREADS = 256;  // grid-stride reductions

__global__ void final_sum_k(const float *__restrict__ part, float *__restrict__ out,
                            int slot, int nparts, int off)
{
    __shared__ float sm[RED_THREADS];
    float s = 0.0f;
    for (int i = threadIdx.x; i < nparts; i += RED_THREADS) s += part[off + i];
    sm[threadIdx.x] = s;
    __syncthreads();
    for (int o = RED_THREADS / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[slot] = sm[0];
}

__global__ void scal_beta_k(float *s, const int *__restrict__ cnt, int first)
{
    const int c = *cnt;
    const float invN = (c > 0) ? 1.0f / (float)c : 0.0f;
    s[S_BETA] = first ? 0.0f : (s[S_RZ] / s[S_RZOLD]);
    s[S_MEAN] = s[S_SUMZ] * invN;
    s[S_RZOLD] = s[S_RZ];
}

__global__ void scal_alpha_k(float *s)
{
    float d = s[S_PAP];
    s[S_ALPHA] = (d != 0.0f) ? (s[S_RZ] / d) : 0.0f;
}

// q += alpha p and/or r -= alpha Ap (either may be null), with the per-block partial sums of
// r . r.
__global__ void qr_update_k(float *__restrict__ q, float *__restrict__ r,
                            const float *__restrict__ p, const float *__restrict__ ap,
                            const float *__restrict__ s, float *__restrict__ part, size_t n)
{
    float a = s[S_ALPHA];
    float acc = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        if (q != nullptr) q[i] = fmaf(a, p[i], q[i]);
        if (r != nullptr) {
            float rv = fmaf(-a, ap[i], r[i]);
            r[i] = rv;
            acc = fmaf(rv, rv, acc);
        }
    }
    __shared__ float sm[RED_THREADS];
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) part[blockIdx.x] = sm[0];
}

struct Level
{
    int nx, ny, nz;
    size_t n;
    float *wx = nullptr, *wy = nullptr, *wz = nullptr;
    float *idiag = nullptr;
    unsigned char *simple = nullptr;
    float *r = nullptr, *e = nullptr, *t = nullptr;
};

// The 3-D kernels run 64 x 4 threads over (k, j) and one block row per i.
static inline dim3 gridFor(int nx, int ny, int nz)
{
    return dim3((nz + 63) / 64, (ny + 3) / 4, nx);
}
static const dim3 BLK(64, 4, 1);

static inline int lin_blocks(size_t n) { return (int)((n + 255) / 256); }

    // One full step of an advection-reflection fluid solver on a MAC grid: a
    // half step of MacCormack advection, a pressure projection, a reflection
    // through it, a second half step transported by the projected field, and a
    // second projection. The five stages, which field each advection carries and
    // which one transports it, the MacCormack traces and their limiter, and the
    // pure Neumann system the projection solves -- cut around a solid obstacle,
    // with a weight per face -- are all specified in the task description; this
    // block only pins the array formats.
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
    // its position in the array's index space, and interpolate there -- when
    // tracing, when sampling the field being advected, and when sampling the
    // intermediate a MacCormack pass leaves behind, which carries the offset of
    // the component it holds.
    //
    // Three more float32 arrays come alongside, with exactly those shapes, one
    // per face: the fraction of that face open to fluid. Zero on the six sides
    // of the box and on every face the solid covers, one on a face wholly in
    // fluid, and the fraction between on a face the surface crosses. They are
    // fixed for the whole step.
    //
    // The physical domain length len_y comes alongside, and the grid spacing
    // follows as ds = len_y / res_y, with x and z assumed to share it. A trace
    // runs in grid units, so a velocity displaces a point by dt times itself
    // over ds. dt is the timestep of the whole step -- each of the two
    // advections covers half of it -- and tol is the relative residual each of
    // the two pressure systems is solved to.
    //
    // None of the grid beyond these six fields is part of the interface. The
    // intermediate of a MacCormack pass, the fields the stages hand to each
    // other, the pressure and whatever the solver wants are all yours to
    // allocate. How the pressure system is stored and which solver reaches the
    // tolerance are yours to choose; the system itself and the tolerance are
    // not.
    //
    // --- output format -----------------------------------------------------
    // Three float32 arrays with the same staggered shapes as the inputs,
    // holding the field the step leaves. Nothing is written to disk: the caller
    // supplies the destination arrays and output() fills them.
    class McR
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the staggered shapes of the three MAC velocity
        // fields and the three face-weight fields, keep the timestep dt, the
        // physical y-length len_y (ds = len_y/res_y) and the pressure tolerance
        // tol, copy each array into a device buffer of the same layout,
        // allocate a device buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   py::array_t<float, py::array::c_style> w_x,
                   py::array_t<float, py::array::c_style> w_y,
                   py::array_t<float, py::array::c_style> w_z,
                   float dt,
                   float len_y,
                   float tol)
        {
            auto bux = u_x.request(), buy = u_y.request(), buz = u_z.request();
            auto bwx = w_x.request(), bwy = w_y.request(), bwz = w_z.request();
            if (bux.ndim != 3 || bux.shape[0] < 2 || bux.shape[1] < 1 || bux.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            res_x_ = static_cast<int>(bux.shape[0]) - 1;
            res_y_ = static_cast<int>(bux.shape[1]);
            res_z_ = static_cast<int>(bux.shape[2]);
            auto same = [](const py::buffer_info &a, int d0, int d1, int d2)
            {
                return a.ndim == 3 && a.shape[0] == d0 && a.shape[1] == d1 && a.shape[2] == d2;
            };
            const int rx = res_x_, ry = res_y_, rz = res_z_;
            if (!same(buy, rx, ry + 1, rz))
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (!same(buz, rx, ry, rz + 1))
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            if (!same(bwx, rx + 1, ry, rz))
                throw std::runtime_error("w_x must have shape (res_x+1, res_y, res_z)");
            if (!same(bwy, rx, ry + 1, rz))
                throw std::runtime_error("w_y must have shape (res_x, res_y+1, res_z)");
            if (!same(bwz, rx, ry, rz + 1))
                throw std::runtime_error("w_z must have shape (res_x, res_y, res_z+1)");
            dt_ = dt;
            len_y_ = len_y;
            tol_ = tol;

            const size_t bytes_x = sizeof(float) * (rx + 1) * ry * rz;
            const size_t bytes_y = sizeof(float) * rx * (ry + 1) * rz;
            const size_t bytes_z = sizeof(float) * rx * ry * (rz + 1);
            ck(cudaMalloc(&d_u_x_, bytes_x), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, bytes_y), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, bytes_z), "cudaMalloc u_z");
            ck(cudaMalloc(&d_w_x_, bytes_x), "cudaMalloc w_x");
            ck(cudaMalloc(&d_w_y_, bytes_y), "cudaMalloc w_y");
            ck(cudaMalloc(&d_w_z_, bytes_z), "cudaMalloc w_z");
            ck(cudaMalloc(&d_o_x_, bytes_x), "cudaMalloc o_x");
            ck(cudaMalloc(&d_o_y_, bytes_y), "cudaMalloc o_y");
            ck(cudaMalloc(&d_o_z_, bytes_z), "cudaMalloc o_z");
            ck(cudaMemcpy(d_u_x_, bux.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, buy.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, buz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D u_z");
            ck(cudaMemcpy(d_w_x_, bwx.ptr, bytes_x, cudaMemcpyHostToDevice), "H2D w_x");
            ck(cudaMemcpy(d_w_y_, bwy.ptr, bytes_y, cudaMemcpyHostToDevice), "H2D w_y");
            ck(cudaMemcpy(d_w_z_, bwz.ptr, bytes_z, cudaMemcpyHostToDevice), "H2D w_z");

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

        ~McR()
        {
            release();
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_w_x_);
            cudaFree(d_w_y_);
            cudaFree(d_w_z_);
            cudaFree(d_o_x_);
            cudaFree(d_o_y_);
            cudaFree(d_o_z_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float dt_ = 0.0f, len_y_ = 0.0f, tol_ = 0.0f;

        // Input device buffers, laid out exactly as u_x, u_y, u_z and w_x,
        // w_y, w_z: float32, row-major, shapes (res_x+1, res_y, res_z),
        // (res_x, res_y+1, res_z) and (res_x, res_y, res_z+1) for the x, y and
        // z faces. compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;
        float *d_w_x_ = nullptr;
        float *d_w_y_ = nullptr;
        float *d_w_z_ = nullptr;

        // Output device buffers, laid out exactly as o_x, o_y and o_z: float32,
        // row-major, the same shapes as u_x, u_y and u_z. compute() writes the
        // result here.
        float *d_o_x_ = nullptr;
        float *d_o_y_ = nullptr;
        float *d_o_z_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            rx_ = res_x_; ry_ = res_y_; rz_ = res_z_;
            ds_ = len_y_ / (float)ry_;
            nc_ = (size_t)rx_ * ry_ * rz_;
            nx_ = (size_t)(rx_ + 1) * ry_ * rz_;
            ny_ = (size_t)rx_ * (ry_ + 1) * rz_;
            nz_ = (size_t)rx_ * ry_ * (rz_ + 1);
            size_t nmax = nx_ > ny_ ? nx_ : ny_;
            if (nz_ > nmax) nmax = nz_;

            // set 0 is the input field, read in place; the output buffers take the step's
            // last stage
            set_[0].x = d_u_x_; set_[0].y = d_u_y_; set_[0].z = d_u_z_;
            for (int s = 1; s < 3; ++s) {
                set_[s].x = (float *)alloc(nx_ * sizeof(float));
                set_[s].y = (float *)alloc(ny_ * sizeof(float));
                set_[s].z = (float *)alloc(nz_ * sizeof(float));
            }
            phat_ = (float *)alloc(nmax * sizeof(float));
            wx_ = d_w_x_; wy_ = d_w_y_; wz_ = d_w_z_;

            b_ = (float *)alloc(nc_ * sizeof(float));
            q_ = (float *)alloc(nc_ * sizeof(float));
            p_ = (float *)alloc(nc_ * sizeof(float));
            p2_ = (float *)alloc(nc_ * sizeof(float));
            ap_ = (float *)alloc(nc_ * sizeof(float));
            r_ = (float *)alloc(nc_ * sizeof(float));
            z_ = (float *)alloc(nc_ * sizeof(float));
            const dim3 g0 = gridFor(rx_, ry_, rz_);
            nblk_ = (int)(g0.x * g0.y * g0.z);
            part_ = (float *)alloc(2 * (size_t)std::max(nblk_, RED_BLOCKS) * sizeof(float));
            sc_ = (float *)alloc(S_NSLOT * sizeof(float));
            ck(cudaMallocHost(&h_val_, sizeof(float)), "cudaMallocHost");
            d_cnt_ = (int *)alloc(2 * sizeof(int));

            mx_ = (unsigned char *)alloc(nx_);
            my_ = (unsigned char *)alloc(ny_);
            mz_ = (unsigned char *)alloc(nz_);

            alloc_levels();
        }

        void compute()
        {
            build_levels();

            const float hdt = 0.5f * dt_;
            VelSet &U = set_[0], &A = set_[1], &B = set_[2];
            VelSet C;
            C.x = d_o_x_; C.y = d_o_y_; C.z = d_o_z_;

            advect(A, U, U, hdt);  // stage 1, with the no-flux zeros
            solve(A);              // stage 2's pressure
            correct(A, &B);        // stages 2 and 3: B = v_half, A = 2 v_half - u_half
            advect(C, A, B, hdt);  // stage 4, with the no-flux zeros
            solve(C);              // stage 5
            correct(C, nullptr);
        }

        void release()
        {
            for (void *p : owned_) cudaFree(p);
            owned_.clear();
            if (h_val_) cudaFreeHost(h_val_);
            h_val_ = nullptr;
            lv_.clear();
        }

        struct VelSet { float *x = nullptr, *y = nullptr, *z = nullptr; };

        void *alloc(size_t bytes)
        {
            void *p = nullptr;
            ck(cudaMalloc(&p, bytes), "cudaMalloc");
            owned_.push_back(p);
            return p;
        }

        // allocate(): the multigrid levels' buffers. Level 0 reads the input weight buffers in
        // place; coarsening halves every extent while all three are even and at least MIN_DIM.
        void alloc_levels()
        {
            Level l0;
            l0.nx = rx_; l0.ny = ry_; l0.nz = rz_;
            l0.n = nc_;
            l0.wx = wx_; l0.wy = wy_; l0.wz = wz_;
            l0.idiag = (float *)alloc(nc_ * sizeof(float));
            l0.simple = (unsigned char *)alloc(nc_);
            l0.t = (float *)alloc(nc_ * sizeof(float));
            lv_.push_back(l0);

            while (true) {
                const Level &f = lv_.back();
                if (f.nx % 2 || f.ny % 2 || f.nz % 2) break;
                if (f.nx < MIN_DIM || f.ny < MIN_DIM || f.nz < MIN_DIM) break;
                if ((int)lv_.size() >= MAX_LEVELS) break;
                Level c;
                c.nx = f.nx / 2; c.ny = f.ny / 2; c.nz = f.nz / 2;
                c.n = (size_t)c.nx * c.ny * c.nz;
                c.wx = (float *)alloc((size_t)(c.nx + 1) * c.ny * c.nz * sizeof(float));
                c.wy = (float *)alloc((size_t)c.nx * (c.ny + 1) * c.nz * sizeof(float));
                c.wz = (float *)alloc((size_t)c.nx * c.ny * (c.nz + 1) * sizeof(float));
                c.idiag = (float *)alloc(c.n * sizeof(float));
                c.simple = (unsigned char *)alloc(c.n);
                c.r = (float *)alloc(c.n * sizeof(float));
                c.e = (float *)alloc(c.n * sizeof(float));
                c.t = (float *)alloc(c.n * sizeof(float));
                lv_.push_back(c);
            }
        }

        // compute(): the face masks, the coarse weights, each level's inverse diagonal and
        // cell flags, and the count of pressure unknowns (left on the device, in d_cnt_[0]).
        void build_levels()
        {
            build_mask_k<<<lin_blocks(nx_), 256>>>(wx_, mx_, nx_);
            build_mask_k<<<lin_blocks(ny_), 256>>>(wy_, my_, ny_);
            build_mask_k<<<lin_blocks(nz_), 256>>>(wz_, mz_, nz_);

            for (size_t i = 1; i < lv_.size(); ++i) {
                const Level &f = lv_[i - 1];
                const Level &c = lv_[i];
                coarsen_wx<<<gridFor(c.nx + 1, c.ny, c.nz), BLK>>>(f.wx, c.wx, c.nx + 1, c.ny, c.nz);
                coarsen_wy<<<gridFor(c.nx, c.ny + 1, c.nz), BLK>>>(f.wy, c.wy, c.nx, c.ny + 1, c.nz);
                coarsen_wz<<<gridFor(c.nx, c.ny, c.nz + 1), BLK>>>(f.wz, c.wz, c.nx, c.ny, c.nz + 1);
            }

            ck(cudaMemsetAsync(d_cnt_, 0, 2 * sizeof(int)), "cudaMemsetAsync");
            for (size_t i = 0; i < lv_.size(); ++i) {
                Level &l = lv_[i];
                build_diag<<<gridFor(l.nx, l.ny, l.nz), BLK>>>(
                    l.wx, l.wy, l.wz, l.idiag, l.simple,
                    (i == 0) ? d_cnt_ : (d_cnt_ + 1), l.nx, l.ny, l.nz);
            }
            for (size_t i = 0; i < lv_.size(); ++i) {
                Level &l = lv_[i];
                mark_nbr_k<<<gridFor(l.nx, l.ny, l.nz), BLK>>>(l.simple, l.nx, l.ny, l.nz);
            }
        }

        // MacCormack advection of the field q by the velocity w over dt, into out; the second
        // pass writes the no-flux zeros.
        void advect(VelSet &out, const VelSet &q, const VelSet &w, float dt)
        {
            const float c = dt / ds_;
            adv_pass1<0><<<gridFor(rx_ + 1, ry_, rz_), BLK>>>(q.x, w.x, w.y, w.z, phat_, rx_, ry_, rz_, c);
            adv_pass2<0><<<gridFor(rx_ + 1, ry_, rz_), BLK>>>(q.x, phat_, w.x, w.y, w.z, mx_, out.x, rx_, ry_, rz_, c);
            adv_pass1<1><<<gridFor(rx_, ry_ + 1, rz_), BLK>>>(q.y, w.x, w.y, w.z, phat_, rx_, ry_, rz_, c);
            adv_pass2<1><<<gridFor(rx_, ry_ + 1, rz_), BLK>>>(q.y, phat_, w.x, w.y, w.z, my_, out.y, rx_, ry_, rz_, c);
            adv_pass1<2><<<gridFor(rx_, ry_, rz_ + 1), BLK>>>(q.z, w.x, w.y, w.z, phat_, rx_, ry_, rz_, c);
            adv_pass2<2><<<gridFor(rx_, ry_, rz_ + 1), BLK>>>(q.z, phat_, w.x, w.y, w.z, mz_, out.z, rx_, ry_, rz_, c);
        }

        // One multigrid V-cycle with damped-Jacobi smoothing: e ~ A^-1 r on level lvl, from
        // zero. Returns the buffer holding the result. With red, the last level-0 sweep also
        // leaves the per-block partial sums of z . r and of z in part_.
        float *vcycle(int lvl, float *r, float *e, bool red = false)
        {
            Level &L = lv_[lvl];
            dim3 g = gridFor(L.nx, L.ny, L.nz);
            const bool coarsest = (lvl + 1 == (int)lv_.size());
            const int npre = coarsest ? NCOARSE : (lvl == 0 ? NPRE : NPRE2);
            const int npost = (lvl == 0) ? NPOST : NPOST2;

            float *cur = e, *oth = L.t;
            if (npre == 1 && !coarsest) {
                // one sweep from zero, fused with the residual it leaves
                Level &Cf = lv_[lvl + 1];
                jac0_res_k<<<g, BLK>>>(r, L.idiag, L.wx, L.wy, L.wz, L.simple, e, L.t,
                                       L.nx, L.ny, L.nz, OMEGA);
                restrict_k<<<gridFor(Cf.nx, Cf.ny, Cf.nz), BLK>>>(L.t, Cf.r, Cf.nx, Cf.ny, Cf.nz);
                float *cce = vcycle(lvl + 1, Cf.r, Cf.e);
                prolong_k<<<g, BLK>>>(cce, e, L.nx, L.ny, L.nz, Cf.nx, Cf.ny, Cf.nz);
            } else {
                jacobi0_k<<<lin_blocks(L.n), 256>>>(r, L.idiag, L.simple, cur, L.n, OMEGA);
                for (int s = 1; s < npre; ++s) {
                    jacobi_k<false><<<g, BLK>>>(cur, r, L.wx, L.wy, L.wz, L.simple, oth,
                                                nullptr, L.nx, L.ny, L.nz, OMEGA);
                    std::swap(cur, oth);
                }
                if (coarsest) return cur;

                Level &Cl = lv_[lvl + 1];
                oth = (cur == e) ? L.t : e;
                residual_k<<<g, BLK>>>(cur, r, L.wx, L.wy, L.wz, L.simple, oth, L.nx, L.ny, L.nz);
                restrict_k<<<gridFor(Cl.nx, Cl.ny, Cl.nz), BLK>>>(oth, Cl.r, Cl.nx, Cl.ny, Cl.nz);
                float *ce = vcycle(lvl + 1, Cl.r, Cl.e);
                prolong_k<<<g, BLK>>>(ce, cur, L.nx, L.ny, L.nz, Cl.nx, Cl.ny, Cl.nz);
            }
            oth = (cur == e) ? L.t : e;
            for (int s = 0; s < npost; ++s) {
                if (red && s == npost - 1)
                    jacobi_k<true><<<g, BLK>>>(cur, r, L.wx, L.wy, L.wz, L.simple, oth,
                                               part_, L.nx, L.ny, L.nz, OMEGA);
                else
                    jacobi_k<false><<<g, BLK>>>(cur, r, L.wx, L.wy, L.wz, L.simple, oth,
                                                nullptr, L.nx, L.ny, L.nz, OMEGA);
                std::swap(cur, oth);
            }
            return cur;
        }

        float fetch(int slot)
        {
            ck(cudaMemcpyAsync(h_val_, sc_ + slot, sizeof(float), cudaMemcpyDeviceToHost),
               "D2H scalar");
            ck(cudaStreamSynchronize(0), "cudaStreamSynchronize");
            return h_val_[0];
        }

        // Solves the pressure system of the field u into q_: multigrid-preconditioned CG from
        // zero, the preconditioned residual kept off the null space. Stops when the recurrence
        // residual is below tol and the true residual confirms it; if it does not, CG restarts
        // from the true residual. A zero right-hand side leaves q = 0.
        void solve(const VelSet &u)
        {
            Level &L = lv_[0];
            const dim3 g = gridFor(rx_, ry_, rz_);
            ck(cudaMemsetAsync(q_, 0, nc_ * sizeof(float)), "cudaMemsetAsync");
            divergence_k<<<g, BLK>>>(u.x, u.y, u.z, wx_, wy_, wz_, L.simple, b_, r_, part_,
                                     rx_, ry_, rz_);
            final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_RR, nblk_, 0);
            const float bb = fetch(S_RR);
            if (!(bb > 0.0f)) return;
            const float target = tol_ * tol_ * bb;

            ck(cudaMemsetAsync(p_, 0, nc_ * sizeof(float)), "cudaMemsetAsync");
            // q += alpha p is deferred into the next iteration's pmatvec_k; `pending` says the
            // current p's update has not reached q yet.
            bool restart = true, pending = false;
            for (int it = 0; it < MAX_ITERS; ++it) {
                float *zz = vcycle(0, r_, z_, true);
                final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_RZ, nblk_, 0);
                final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_SUMZ, nblk_, nblk_);
                scal_beta_k<<<1, 1>>>(sc_, d_cnt_, restart ? 1 : 0);
                restart = false;
                pmatvec_k<<<g, BLK>>>(zz, p_, p2_, pending ? q_ : nullptr, wx_, wy_, wz_,
                                      L.simple, sc_, ap_, part_, rx_, ry_, rz_);
                std::swap(p_, p2_);
                final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_PAP, nblk_, 0);
                scal_alpha_k<<<1, 1>>>(sc_);
                qr_update_k<<<RED_BLOCKS, RED_THREADS>>>(nullptr, r_, p_, ap_, sc_, part_, nc_);
                pending = true;
                final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_RR, RED_BLOCKS, 0);
                if (fetch(S_RR) > target) continue;
                qr_update_k<<<RED_BLOCKS, RED_THREADS>>>(q_, nullptr, p_, nullptr, sc_, part_,
                                                         nc_);
                pending = false;
                true_residual_k<<<g, BLK>>>(q_, b_, wx_, wy_, wz_, L.simple, r_, part_, rx_,
                                            ry_, rz_);
                final_sum_k<<<1, RED_THREADS>>>(part_, sc_, S_RR, nblk_, 0);
                if (!(fetch(S_RR) > target)) break;
                restart = true;
            }
            if (pending)
                qr_update_k<<<RED_BLOCKS, RED_THREADS>>>(q_, nullptr, p_, nullptr, sc_, part_,
                                                         nc_);
        }

        // Stage 2's and 5's correction; with v given, also stage 3's reflection (see correct_k).
        void correct(VelSet &u, VelSet *v)
        {
            if (v != nullptr) {
                correct_k<0, true><<<gridFor(rx_ + 1, ry_, rz_), BLK>>>(u.x, v->x, mx_, q_, rx_, ry_, rz_);
                correct_k<1, true><<<gridFor(rx_, ry_ + 1, rz_), BLK>>>(u.y, v->y, my_, q_, rx_, ry_, rz_);
                correct_k<2, true><<<gridFor(rx_, ry_, rz_ + 1), BLK>>>(u.z, v->z, mz_, q_, rx_, ry_, rz_);
            } else {
                correct_k<0, false><<<gridFor(rx_ + 1, ry_, rz_), BLK>>>(u.x, nullptr, mx_, q_, rx_, ry_, rz_);
                correct_k<1, false><<<gridFor(rx_, ry_ + 1, rz_), BLK>>>(u.y, nullptr, my_, q_, rx_, ry_, rz_);
                correct_k<2, false><<<gridFor(rx_, ry_, rz_ + 1), BLK>>>(u.z, nullptr, mz_, q_, rx_, ry_, rz_);
            }
        }

        static constexpr int NPRE = 1, NPOST = 1, NCOARSE = 12, NPRE2 = 2, NPOST2 = 2;
        static constexpr float OMEGA = 0.85f;
        static constexpr int MIN_DIM = 16, MAX_LEVELS = 8, MAX_ITERS = 200;

        int rx_ = 0, ry_ = 0, rz_ = 0;
        size_t nc_ = 0, nx_ = 0, ny_ = 0, nz_ = 0;
        float ds_ = 1.0f;
        VelSet set_[3];
        float *phat_ = nullptr;
        float *wx_ = nullptr, *wy_ = nullptr, *wz_ = nullptr;
        float *b_ = nullptr, *q_ = nullptr, *p_ = nullptr, *p2_ = nullptr, *ap_ = nullptr;
        float *r_ = nullptr, *z_ = nullptr;
        float *part_ = nullptr, *sc_ = nullptr, *h_val_ = nullptr;
        int *d_cnt_ = nullptr;
        unsigned char *mx_ = nullptr, *my_ = nullptr, *mz_ = nullptr;
        int nblk_ = 0;
        std::vector<Level> lv_;
        std::vector<void *> owned_;
    };

} // namespace ref_impl

PYBIND11_MODULE(mc_r_ref, m)
{
    m.doc() = "pybind11 + CUDA: one advection-reflection step on a MAC grid";

    py::class_<ref_impl::McR>(m, "McR")
        .def(py::init<>())
        .def("input", &ref_impl::McR::input,
             py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("w_x"), py::arg("w_y"), py::arg("w_z"),
             py::arg("dt"), py::arg("len_y"), py::arg("tol"),
             "Input the three MAC velocity fields and the three face-weight "
             "fields (the fraction of each face open to fluid) and the "
             "timestep dt, len_y (ds = len_y / res_y) and the pressure "
             "tolerance tol, copy the arrays to the device, keep the scalars, "
             "and allocate.")
        .def("exec", &ref_impl::McR::exec,
             "Run one advection-reflection step on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::McR::output,
             py::arg("o_x"), py::arg("o_y"), py::arg("o_z"),
             "Output the stepped velocity fields back into numpy arrays.");
}
