#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // Finds, for every vertex of a cloth, the earliest time during the step at
    // which it comes within the cloth's thickness of another vertex. Every
    // vertex travels in a straight line from its start position to its proposed
    // end position over a step of duration 1, so the squared separation of a
    // pair is a quadratic in time and a contact is where that quadratic first
    // falls to the squared thickness. The quadratic, the order its cases are
    // taken in, the arrangement its root is formed by and the pairs that are
    // excluded are all specified in the task description; this block pins the
    // array formats and summarises the query. Nothing constrains how candidate
    // pairs are found.
    //
    // --- input format ------------------------------------------------------
    // par_x and par_y are float32 and C-contiguous:
    //
    //   par_x[c, i]  shape (3, num_vertices): component c of vertex i's
    //                position at the start of the step, c = 0, 1, 2 for x, y, z
    //   par_y[c, i]  shape (3, num_vertices): the same for its proposed
    //                position at the end of the step
    //
    // The vertex count is inferred from those shapes. par_h is the thickness, a
    // single positive scalar. There is no connectivity array: the query has no
    // use for one.
    //
    // --- the query ---------------------------------------------------------
    // For vertices i and j, with D0 = x_i - x_j and dD = (y_i - y_j) - D0, the
    // squared separation less the squared thickness is
    //
    //   g(t) = a t^2 + b t + c,   a = dD . dD,  b = 2 (D0 . dD),
    //                             c = D0 . D0 - h^2
    //
    // and the pair's time of impact is the smallest t in [0, 1] with g(t) <= 0:
    // 0 if c <= 0; none if b >= 0, which also covers a pair that is not moving
    // relative to each other; none if b^2 - 4ac < 0; and otherwise c / q with
    // q = -(b - s) / 2 and s the square root of the discriminant, which is the
    // smaller root and the one formed away from the cancellation. An impact
    // later than the end of the step does not count. A vertex is not tested
    // against itself and nothing else is excluded, and the coefficients do not
    // depend on which vertex is written first, so a pair has one time of impact
    // belonging to both.
    //
    // A vertex sweeps a segment during the step rather than staying where it
    // starts; the pair touches at a distance rather than at a point, so the
    // thickness has to be allowed for in the search as well as in the test; and
    // both sides of the query are the same kind of object, so every pair is
    // found twice unless something is done about it.
    //
    // --- output format -----------------------------------------------------
    // o_toi: one float32 array of shape (num_vertices,), in the same vertex order as
    // the input, holding the earliest time of impact of each vertex with any
    // other. A vertex that meets nothing reports 1, the end of the step.
    // Nothing is written to disk: the caller supplies the destination array and
    // output() fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Order-preserving float <-> unsigned map, for atomicMin/atomicMax on floats.
    __device__ __forceinline__ unsigned f2u(float f)
    {
        unsigned u = __float_as_uint(f);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    }
    static inline float u2f(unsigned k)
    {
        unsigned u = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    // Bounds of the start positions in x and y, and the largest |displacement| in x and y.
    __global__ void k_extent(int n, const float *__restrict__ px,
                             const float *__restrict__ py, unsigned *red)
    {
        float mnx = 1e30f, mxx = -1e30f, mny = 1e30f, mxy = -1e30f;
        float adx = 0.0f, ady = 0.0f;
        int stride = blockDim.x * gridDim.x;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        {
            float x0 = px[i], x1 = px[n + i];
            float d0 = py[i] - x0, d1 = py[n + i] - x1;
            mnx = fminf(mnx, x0);
            mxx = fmaxf(mxx, x0);
            mny = fminf(mny, x1);
            mxy = fmaxf(mxy, x1);
            adx = fmaxf(adx, fabsf(d0));
            ady = fmaxf(ady, fabsf(d1));
        }
#pragma unroll
        for (int o = 16; o; o >>= 1)
        {
            mnx = fminf(mnx, __shfl_down_sync(0xffffffffu, mnx, o));
            mxx = fmaxf(mxx, __shfl_down_sync(0xffffffffu, mxx, o));
            mny = fminf(mny, __shfl_down_sync(0xffffffffu, mny, o));
            mxy = fmaxf(mxy, __shfl_down_sync(0xffffffffu, mxy, o));
            adx = fmaxf(adx, __shfl_down_sync(0xffffffffu, adx, o));
            ady = fmaxf(ady, __shfl_down_sync(0xffffffffu, ady, o));
        }
        if ((threadIdx.x & 31) == 0)
        {
            atomicMin(&red[0], f2u(mnx));
            atomicMax(&red[1], f2u(mxx));
            atomicMin(&red[2], f2u(mny));
            atomicMax(&red[3], f2u(mxy));
            atomicMax(&red[4], f2u(adx));
            atomicMax(&red[5], f2u(ady));
        }
    }

    // 2-D grid over the start positions in x and y (every z shares a column), stored as
    // 32 x 32 tiles of cells so that neighbouring rows of a tile are contiguous.
    struct Grid
    {
        float ox, oy;
        float ix, iy;
        int gx, gy;
        int tgx;
    };

    constexpr int TXS = 5, TYS = 5, TXN = 1 << TXS, TYN = 1 << TYS;
    __host__ __device__ __forceinline__ int cell_index(int cx, int cy, Grid g)
    {
        int t = (cy >> TYS) * g.tgx + (cx >> TXS);
        return (t << (TXS + TYS)) | ((cx & (TXN - 1)) << TYS) | (cy & (TYN - 1));
    }

    __device__ __forceinline__ int cell_of(int n, int i, const float *px, Grid g)
    {
        int cx = (int)floorf((px[i] - g.ox) * g.ix);
        int cy = (int)floorf((px[n + i] - g.oy) * g.iy);
        cx = min(max(cx, 0), g.gx - 1);
        cy = min(max(cy, 0), g.gy - 1);
        return cell_index(cx, cy, g);
    }

    __global__ void k_count(int n, const float *__restrict__ px, Grid g,
                            unsigned *__restrict__ cnt)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        atomicAdd(&cnt[cell_of(n, i, px, g)], 1u);
    }

    // Vertices per scatter thread (STRIPE, taken seg apart so each thread's atomics go to
    // unrelated cells and overlap), blocks of the extent reduction, and block sizes.
    constexpr int STRIPE = 4, RBLK = 1024, SB = 256, QB = 128;

    // Sort the vertices by cell: packA = (x, y.x), packB = (y.y, y.z), packI = original index.
    __global__ __launch_bounds__(SB) void k_scatter(
        int seg, int n, const float *__restrict__ px,
        const float *__restrict__ py, Grid g,
        unsigned *__restrict__ cursor, float4 *__restrict__ packA,
        float2 *__restrict__ packB, unsigned *__restrict__ packI)
    {
        int base = blockIdx.x * blockDim.x + threadIdx.x;
        if (base >= seg)
            return;
        float X[STRIPE], Y[STRIPE], Z[STRIPE], U[STRIPE], V[STRIPE], W[STRIPE];
        int I[STRIPE];
#pragma unroll
        for (int k = 0; k < STRIPE; ++k)
        {
            int i = base + k * seg;
            I[k] = i;
            if (i < n)
            {
                X[k] = px[i];
                Y[k] = px[n + i];
                Z[k] = px[2 * n + i];
                U[k] = py[i];
                V[k] = py[n + i];
                W[k] = py[2 * n + i];
            }
        }
        unsigned p[STRIPE];
#pragma unroll
        for (int k = 0; k < STRIPE; ++k)
            if (I[k] < n)
            {
                int cx = min(max((int)floorf((X[k] - g.ox) * g.ix), 0), g.gx - 1);
                int cy = min(max((int)floorf((Y[k] - g.oy) * g.iy), 0), g.gy - 1);
                p[k] = atomicAdd(&cursor[cell_index(cx, cy, g)], 1u);
            }
#pragma unroll
        for (int k = 0; k < STRIPE; ++k)
            if (I[k] < n)
            {
                packA[p[k]] = make_float4(X[k], Y[k], Z[k], U[k]);
                packB[p[k]] = make_float2(V[k], W[k]);
                packI[p[k]] = (unsigned)I[k];
            }
    }

    // One thread per (sorted) vertex i scans its own cell and the adjacent ones in x and y;
    // compute() sizes the cells so that every pair in contact is found there.
    __global__ __launch_bounds__(QB) void k_query(
        int n, const float4 *__restrict__ packA,
        const float2 *__restrict__ packB, const unsigned *__restrict__ packI,
        const unsigned *__restrict__ start, Grid g, float h2,
        float *__restrict__ toi)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n)
            return;

        float4 A = packA[i];
        float2 B = packB[i];
        unsigned oi = packI[i];
        float xi0 = A.x, xi1 = A.y, xi2 = A.z;
        float yi0 = A.w, yi1 = B.x, yi2 = B.y;

        int cx = min(max((int)floorf((xi0 - g.ox) * g.ix), 0), g.gx - 1);
        int cy = min(max((int)floorf((xi1 - g.oy) * g.iy), 0), g.gy - 1);
        int x0 = max(cx - 1, 0), x1 = min(cx + 1, g.gx - 1);
        int y0 = max(cy - 1, 0), y1 = min(cy + 1, g.gy - 1);

        float best = 1.0f;
        int rx = x0, ya = y0, j = 0, hi = 0;
        for (;;)
        {
            if (j >= hi)
            {
                if (ya > y1)
                {
                    ya = y0;
                    if (++rx > x1)
                        break;
                }
                int yb = min(y1, ya | (TYN - 1));
                int m = cell_index(rx, ya, g);
                j = (int)start[m];
                hi = (int)start[m + (yb - ya) + 1];
                ya = yb + 1;
                continue;
            }

            float4 P = packA[j];
            float2 Q = packB[j];
            ++j;
            float D0 = xi0 - P.x;
            float D1 = xi1 - P.y;
            float D2 = xi2 - P.z;
            float c = D0 * D0 + D1 * D1 + D2 * D2 - h2;
            // dD = (y_i - y_j) - (x_i - x_j); bh = b / 2 and dq = disc / 4, so the root
            // c / q with q = -(b - s) / 2 is c / (sqrt(dq) - bh).
            float E0 = (yi0 - P.w) - D0;
            float E1 = (yi1 - Q.x) - D1;
            float E2 = (yi2 - Q.y) - D2;
            if (c <= 0.0f)
            {
                if (j - 1 == i)
                    continue;
                best = 0.0f;
                goto done;
            }
            {
                float bh = D0 * E0 + D1 * E1 + D2 * E2;
                if (bh >= 0.0f)
                    continue;
                float a = E0 * E0 + E1 * E1 + E2 * E2;
                float dq = bh * bh - a * c;
                if (dq < 0.0f)
                    continue;
                float t = c / (sqrtf(dq) - bh);
                if (t <= 1.0f)
                    best = fminf(best, t);
            }
        }
    done:
        toi[oi] = best;
    }

    class CcdVv
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_x,
                   py::array_t<float, py::array::c_style> par_y,
                   float par_h)
        {
            auto bx = par_x.request(), by = par_y.request();
            if (bx.ndim != 2 || bx.shape[0] != 3)
                throw std::runtime_error("par_x must have shape (3, num_vertices)");
            num_vertices_ = static_cast<int>(bx.shape[1]);
            if (by.ndim != 2 || by.shape[0] != 3 || by.shape[1] != num_vertices_)
                throw std::runtime_error("par_y must have shape (3, num_vertices)");
            if (!(par_h > 0.0f))
                throw std::runtime_error("par_h must be positive");
            par_h_ = par_h;

            ck(cudaMalloc(&d_par_x_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_x");
            ck(cudaMalloc(&d_par_y_, sizeof(float) * 3 * num_vertices_), "cudaMalloc par_y");
            ck(cudaMalloc(&d_o_toi_, sizeof(float) * num_vertices_), "cudaMalloc o_toi");
            ck(cudaMemcpy(d_par_x_, bx.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_x");
            ck(cudaMemcpy(d_par_y_, by.ptr, sizeof(float) * 3 * num_vertices_,
                          cudaMemcpyHostToDevice), "H2D par_y");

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

        // (3) output: copy the output device buffer into the provided numpy
        // array of shape (num_vertices,).
        void output(py::array_t<float, py::array::c_style> o_toi)
        {
            auto bt = o_toi.request();
            if (bt.ndim != 1 || bt.shape[0] != num_vertices_)
                throw std::runtime_error("o_toi must have shape (num_vertices,)");
            ck(cudaMemcpy(bt.ptr, d_o_toi_, sizeof(float) * num_vertices_,
                          cudaMemcpyDeviceToHost), "D2H o_toi");
        }

        ~CcdVv()
        {
            release();
            cudaFree(d_par_x_);
            cudaFree(d_par_y_);
            cudaFree(d_o_toi_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_vertices_ = 0;
        float par_h_ = 0.0f;

        // Input device buffers, laid out exactly as par_x and par_y: float32,
        // (3, num_vertices), row-major. compute() may overwrite them.
        float *d_par_x_ = nullptr;
        float *d_par_y_ = nullptr;

        // Output device buffer, laid out exactly as o_toi: float32,
        // (num_vertices,), row-major. compute() writes the result here.
        float *d_o_toi_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            n_ = num_vertices_;
            h_ = par_h_;
            if (n_ == 0)
                return;

            ck(cudaMalloc(&d_packA_, (size_t)n_ * sizeof(float4)), "malloc packA");
            ck(cudaMalloc(&d_packB_, (size_t)n_ * sizeof(float2)), "malloc packB");
            ck(cudaMalloc(&d_packI_, (size_t)n_ * sizeof(unsigned)), "malloc packI");
            ck(cudaMalloc(&d_red_, 6 * sizeof(unsigned)), "malloc red");

            max_cells_ = (size_t)n_ * 8 + 1024;
            ck(cudaMalloc(&d_cnt_, (max_cells_ + 1) * sizeof(unsigned)), "malloc cnt");
            ck(cudaMalloc(&d_start_, (max_cells_ + 2) * sizeof(unsigned)), "malloc start");

            // a size query only: with a null buffer cub launches nothing
            size_t tb = 0;
            cub::DeviceScan::ExclusiveSum(nullptr, tb, (unsigned *)nullptr,
                                          (unsigned *)nullptr, (int)(max_cells_ + 1));
            tmp_bytes_ = tb;
            ck(cudaMalloc(&d_tmp_, tmp_bytes_), "malloc scan tmp");
        }

        void compute()
        {
            if (n_ == 0)
                return;
            const int B = 256;
            int nb = (n_ + B - 1) / B;

            unsigned init[6] = {0xFFFFFFFFu, 0u, 0xFFFFFFFFu, 0u, 0u, 0u};
            ck(cudaMemcpyAsync(d_red_, init, sizeof(init), cudaMemcpyHostToDevice, 0), "init red");
            int rb = std::min(nb, RBLK);
            k_extent<<<rb, B>>>(n_, d_par_x_, d_par_y_, d_red_);

            unsigned red[6];
            ck(cudaMemcpyAsync(red, d_red_, sizeof(red), cudaMemcpyDeviceToHost, 0), "red D2H");
            ck(cudaStreamSynchronize(0), "red sync");

            float mnx = u2f(red[0]), mxx = u2f(red[1]);
            float mny = u2f(red[2]), mxy = u2f(red[3]);
            float adx = u2f(red[4]), ady = u2f(red[5]);

            // Two vertices in contact are within r = h + 2 max|displacement| of each other at
            // the start along each axis (r gets a relative margin and a few ulps of the
            // coordinates for rounding). Cells at least r wide, enlarged further by the
            // rounding of a cell coordinate (about 3.6e-7 x the cell count along the axis),
            // put such a pair in the same or adjacent cells.
            float ex = mxx - mnx, ey = mxy - mny;
            float sx = (2.0f * adx + h_) * 1.0001f + 4.8e-7f * fmaxf(fabsf(mnx), fabsf(mxx));
            float sy = (2.0f * ady + h_) * 1.0001f + 4.8e-7f * fmaxf(fabsf(mny), fabsf(mxy));
            sx = fmaxf(sx, fmaxf(ex, 1.0f) * 1e-4f);
            sy = fmaxf(sy, fmaxf(ey, 1.0f) * 1e-4f);
            {
                float gm = fmaxf(ex / sx, ey / sy) + 1.0f;
                float k = 1.0f / fmaxf(1.0f - 3.6e-7f * gm, 0.5f);
                if (3.6e-7f * gm > 0.5f)
                    k = 3.6e-7f * gm * 4.0f;
                sx *= k;
                sy *= k;
            }
            Grid g;
            g.ox = mnx;
            g.oy = mny;
            long long tx, ty;
            for (;;)
            {
                g.ix = 1.0f / sx;
                g.iy = 1.0f / sy;
                g.gx = (int)std::floor(ex * g.ix) + 1;
                g.gy = (int)std::floor(ey * g.iy) + 1;
                tx = (g.gx + TXN - 1) / TXN;
                ty = (g.gy + TYN - 1) / TYN;
                if (tx * ty * (long long)(TXN * TYN) <= (long long)max_cells_)
                    break;
                sx *= 1.3f;
                sy *= 1.3f;
            }
            g.tgx = (int)tx;
            size_t ncell = (size_t)tx * (size_t)ty * (TXN * TYN);

            ck(cudaMemsetAsync(d_cnt_, 0, (ncell + 1) * sizeof(unsigned), 0), "clear cnt");
            ck(cudaMemsetAsync(d_start_, 0, sizeof(unsigned), 0), "clear start");
            k_count<<<nb, B>>>(n_, d_par_x_, g, d_cnt_);
            size_t tb = tmp_bytes_;
            ck(cub::DeviceScan::ExclusiveSum(d_tmp_, tb, d_cnt_, d_start_ + 1,
                                             (int)(ncell + 1), 0), "scan");
            int seg = (n_ + STRIPE - 1) / STRIPE;
            k_scatter<<<(seg + SB - 1) / SB, SB>>>(seg, n_, d_par_x_, d_par_y_, g,
                                                   d_start_ + 1, d_packA_,
                                                   d_packB_, d_packI_);

            k_query<<<(n_ + QB - 1) / QB, QB>>>(n_, d_packA_, d_packB_,
                                               d_packI_, d_start_, g,
                                               h_ * h_, d_o_toi_);
        }

        void release()
        {
            void *ps[] = {d_packA_, d_packB_, d_packI_, d_red_, d_cnt_, d_start_, d_tmp_};
            for (void *p : ps)
                if (p)
                    cudaFree(p);
            d_packA_ = nullptr;
            d_packB_ = nullptr;
            d_packI_ = nullptr;
            d_red_ = d_cnt_ = d_start_ = nullptr;
            d_tmp_ = nullptr;
        }

        int n_ = 0;
        float h_ = 0.0f;
        size_t max_cells_ = 0, tmp_bytes_ = 0;
        float4 *d_packA_ = nullptr;
        float2 *d_packB_ = nullptr;
        unsigned *d_packI_ = nullptr;
        unsigned *d_red_ = nullptr, *d_cnt_ = nullptr, *d_start_ = nullptr;
        void *d_tmp_ = nullptr;
    };

} // namespace ref_impl

PYBIND11_MODULE(ccd_vv_ref, m)
{
    m.doc() = "pybind11 + CUDA: vertex-vertex continuous collision detection for cloth";

    py::class_<ref_impl::CcdVv>(m, "CcdVv")
        .def(py::init<>())
        .def("input", &ref_impl::CcdVv::input,
             py::arg("par_x"), py::arg("par_y"), py::arg("par_h"),
             "Input the start and end vertex positions and the thickness, copy"
             " the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::CcdVv::exec,
             "Run the continuous collision query on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::CcdVv::output,
             py::arg("o_toi"),
             "Output the per-vertex earliest time of impact back into a numpy "
             "array of shape (num_vertices,).");
}
