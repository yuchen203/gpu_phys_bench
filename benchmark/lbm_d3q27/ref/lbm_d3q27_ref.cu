#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // One kernel does collision and streaming together (push): each thread
    // loads one cell's 27 distributions (coalesced along z), relaxes them with
    // TRT, and stores each one at the neighbour its direction points to. When
    // a block holds a whole z-row (res_z <= kTZ and a multiple of 32), the
    // z-shift is done in registers with warp shuffles, and the values crossing
    // a warp boundary go through shared memory, so every store is an aligned,
    // fully coalesced row write. Otherwise the neighbour index is wrapped per
    // store.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    struct Par
    {
        int rx, ry, rz;
        long long ncell;
        float wp, wm;
    };

    // Lattice weights by speed class: rest, face, edge, corner.
    constexpr float kW0 = 8.0f / 27.0f;
    constexpr float kW1 = 2.0f / 27.0f;
    constexpr float kW2 = 1.0f / 54.0f;
    constexpr float kW3 = 1.0f / 216.0f;

    constexpr int kTZ = 256;                       // threads per block, along z
    constexpr int kEdgePitch = 2 * (kTZ / 32);     // first/last lane per warp

    // TRT on an opposite pair (fi, fj = f_i*): wr = w_i * rho, cu = c_i . u,
    // base = 1 - 1.5 u.u.
    __device__ __forceinline__ void collide_pair(float fi, float fj, float wr,
                                                 float cu, float base,
                                                 float wp, float wm,
                                                 float &oi, float &oj)
    {
        float ep = wr * (base + 4.5f * cu * cu);
        float em = 3.0f * wr * cu;
        float a = wp * (0.5f * (fi + fj) - ep);
        float b = wm * (0.5f * (fi - fj) - em);
        oi = fi - a - b;
        oj = fj - a + b;
    }

    // TRT collision of one cell; directions 2k-1 and 2k are opposites.
    __device__ __forceinline__ void collide_cell(const float *g, float *r, const Par p)
    {
        float s1 = g[1] + g[2], d1 = g[1] - g[2];
        float s2 = g[3] + g[4], d2 = g[3] - g[4];
        float s3 = g[5] + g[6], d3 = g[5] - g[6];
        float s4 = g[7] + g[8], d4 = g[7] - g[8];
        float s5 = g[9] + g[10], d5 = g[9] - g[10];
        float s6 = g[11] + g[12], d6 = g[11] - g[12];
        float s7 = g[13] + g[14], d7 = g[13] - g[14];
        float s8 = g[15] + g[16], d8 = g[15] - g[16];
        float s9 = g[17] + g[18], d9 = g[17] - g[18];
        float s10 = g[19] + g[20], d10 = g[19] - g[20];
        float s11 = g[21] + g[22], d11 = g[21] - g[22];
        float s12 = g[23] + g[24], d12 = g[23] - g[24];
        float s13 = g[25] + g[26], d13 = g[25] - g[26];

        float rho = g[0] + (s1 + s2 + s3) + (s4 + s5 + s6) + (s7 + s8 + s9)
                    + (s10 + s11 + s12 + s13);
        float inv = __frcp_rn(rho);
        float ux = (d1 + d4 + d5 + d6 + d7 + d10 + d11 + d12 - d13) * inv;
        float uy = (d2 + d4 - d5 + d8 + d9 + d10 + d11 - d12 + d13) * inv;
        float uz = (d3 + d6 - d7 + d8 - d9 + d10 - d11 + d12 + d13) * inv;

        float base = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);
        float r0 = kW0 * rho, r1 = kW1 * rho, r2 = kW2 * rho, r3 = kW3 * rho;

        r[0] = g[0] - p.wp * (g[0] - r0 * base);
        collide_pair(g[1], g[2], r1, ux, base, p.wp, p.wm, r[1], r[2]);
        collide_pair(g[3], g[4], r1, uy, base, p.wp, p.wm, r[3], r[4]);
        collide_pair(g[5], g[6], r1, uz, base, p.wp, p.wm, r[5], r[6]);
        collide_pair(g[7], g[8], r2, ux + uy, base, p.wp, p.wm, r[7], r[8]);
        collide_pair(g[9], g[10], r2, ux - uy, base, p.wp, p.wm, r[9], r[10]);
        collide_pair(g[11], g[12], r2, ux + uz, base, p.wp, p.wm, r[11], r[12]);
        collide_pair(g[13], g[14], r2, ux - uz, base, p.wp, p.wm, r[13], r[14]);
        collide_pair(g[15], g[16], r2, uy + uz, base, p.wp, p.wm, r[15], r[16]);
        collide_pair(g[17], g[18], r2, uy - uz, base, p.wp, p.wm, r[17], r[18]);
        collide_pair(g[19], g[20], r3, ux + uy + uz, base, p.wp, p.wm, r[19], r[20]);
        collide_pair(g[21], g[22], r3, ux + uy - uz, base, p.wp, p.wm, r[21], r[22]);
        collide_pair(g[23], g[24], r3, ux - uy + uz, base, p.wp, p.wm, r[23], r[24]);
        collide_pair(g[25], g[26], r3, -ux + uy + uz, base, p.wp, p.wm, r[25], r[26]);
    }

    // Store v, direction i of cell (x, y, z), at cell (x, y, z) + c_i. In the
    // Aligned case the thread instead writes its own z, taking the value from
    // the lane (or, across a warp boundary, the edge slot) it arrives from.
    template <int CX, int CY, int CZ, bool Aligned>
    __device__ __forceinline__ void push(float *__restrict__ out, float v,
                                         int i, int x, int y, int z, const Par p,
                                         const float *edges)
    {
        int dx = x + CX;
        if (CX > 0) { if (dx >= p.rx) dx -= p.rx; }
        else if (CX < 0) { if (dx < 0) dx += p.rx; }
        int dy = y + CY;
        if (CY > 0) { if (dy >= p.ry) dy -= p.ry; }
        else if (CY < 0) { if (dy < 0) dy += p.ry; }
        int dz = z;
        if constexpr (Aligned) {
            const int warp = threadIdx.x / 32;
            const int nw = p.rz / 32;
            if constexpr (CZ > 0) {
                v = __shfl_up_sync(0xffffffffu, v, 1);
                if ((threadIdx.x & 31) == 0)
                    v = edges[i * kEdgePitch + 2 * (warp == 0 ? nw - 1 : warp - 1) + 1];
            } else if constexpr (CZ < 0) {
                v = __shfl_down_sync(0xffffffffu, v, 1);
                if ((threadIdx.x & 31) == 31)
                    v = edges[i * kEdgePitch + 2 * (warp + 1 == nw ? 0 : warp + 1)];
            }
        } else {
            dz += CZ;
            if (CZ > 0) { if (dz >= p.rz) dz -= p.rz; }
            else if (CZ < 0) { if (dz < 0) dz += p.rz; }
        }
        out[(long long)i * p.ncell + ((long long)dx * p.ry + dy) * p.rz + dz] = v;
    }

    template <bool Aligned>
    __global__ __launch_bounds__(kTZ) void k_step(const float *__restrict__ f,
                                                  float *__restrict__ out,
                                                  const Par p)
    {
        int z = blockIdx.x * blockDim.x + threadIdx.x;
        if (z >= p.rz)
            return;
        int y = blockIdx.y;
        int x = blockIdx.z;

        long long cell = ((long long)x * p.ry + y) * p.rz + z;
        float g[27];
#pragma unroll
        for (int i = 0; i < 27; ++i)
            g[i] = __ldg(&f[(long long)i * p.ncell + cell]);

        collide_cell(g, g, p);

        __shared__ float edges[27 * kEdgePitch];
        if constexpr (Aligned) {
#pragma unroll
            for (int i = 0; i < 27; ++i) {
                if ((threadIdx.x & 31) == 0) edges[i * kEdgePitch + 2 * (threadIdx.x / 32)] = g[i];
                if ((threadIdx.x & 31) == 31) edges[i * kEdgePitch + 2 * (threadIdx.x / 32) + 1] = g[i];
            }
            __syncthreads();
        }

        push<0, 0, 0, Aligned>(out, g[0], 0, x, y, z, p, edges);
        push<1, 0, 0, Aligned>(out, g[1], 1, x, y, z, p, edges);
        push<-1, 0, 0, Aligned>(out, g[2], 2, x, y, z, p, edges);
        push<0, 1, 0, Aligned>(out, g[3], 3, x, y, z, p, edges);
        push<0, -1, 0, Aligned>(out, g[4], 4, x, y, z, p, edges);
        push<0, 0, 1, Aligned>(out, g[5], 5, x, y, z, p, edges);
        push<0, 0, -1, Aligned>(out, g[6], 6, x, y, z, p, edges);
        push<1, 1, 0, Aligned>(out, g[7], 7, x, y, z, p, edges);
        push<-1, -1, 0, Aligned>(out, g[8], 8, x, y, z, p, edges);
        push<1, -1, 0, Aligned>(out, g[9], 9, x, y, z, p, edges);
        push<-1, 1, 0, Aligned>(out, g[10], 10, x, y, z, p, edges);
        push<1, 0, 1, Aligned>(out, g[11], 11, x, y, z, p, edges);
        push<-1, 0, -1, Aligned>(out, g[12], 12, x, y, z, p, edges);
        push<1, 0, -1, Aligned>(out, g[13], 13, x, y, z, p, edges);
        push<-1, 0, 1, Aligned>(out, g[14], 14, x, y, z, p, edges);
        push<0, 1, 1, Aligned>(out, g[15], 15, x, y, z, p, edges);
        push<0, -1, -1, Aligned>(out, g[16], 16, x, y, z, p, edges);
        push<0, 1, -1, Aligned>(out, g[17], 17, x, y, z, p, edges);
        push<0, -1, 1, Aligned>(out, g[18], 18, x, y, z, p, edges);
        push<1, 1, 1, Aligned>(out, g[19], 19, x, y, z, p, edges);
        push<-1, -1, -1, Aligned>(out, g[20], 20, x, y, z, p, edges);
        push<1, 1, -1, Aligned>(out, g[21], 21, x, y, z, p, edges);
        push<-1, -1, 1, Aligned>(out, g[22], 22, x, y, z, p, edges);
        push<1, -1, 1, Aligned>(out, g[23], 23, x, y, z, p, edges);
        push<-1, 1, -1, Aligned>(out, g[24], 24, x, y, z, p, edges);
        push<-1, 1, 1, Aligned>(out, g[25], 25, x, y, z, p, edges);
        push<1, -1, -1, Aligned>(out, g[26], 26, x, y, z, p, edges);
    }

    class LbmD3Q27
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the array, keep the scalars, copy the input
        // array into a device buffer of the same layout, allocate a device
        // buffer for the output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_f,
                   float omega_plus,
                   float omega_minus)
        {
            auto bf = par_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 27 || bf.shape[1] < 1 || bf.shape[2] < 1 ||
                bf.shape[3] < 1)
                throw std::runtime_error("par_f must have shape (27, res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bf.shape[1]);
            res_y_ = static_cast<int>(bf.shape[2]);
            res_z_ = static_cast<int>(bf.shape[3]);
            num_cells_ = static_cast<long long>(res_x_) * res_y_ * res_z_;
            omega_plus_ = omega_plus;
            omega_minus_ = omega_minus;

            const size_t bytes = sizeof(float) * 27 * static_cast<size_t>(num_cells_);
            ck(cudaMalloc(&d_par_f_, bytes), "cudaMalloc par_f");
            ck(cudaMalloc(&d_o_f_, bytes), "cudaMalloc o_f");
            ck(cudaMemcpy(d_par_f_, bf.ptr, bytes, cudaMemcpyHostToDevice), "H2D par_f");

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
        // array of shape (27, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_f)
        {
            auto bf = o_f.request();
            if (bf.ndim != 4 || bf.shape[0] != 27 || bf.shape[1] != res_x_ ||
                bf.shape[2] != res_y_ || bf.shape[3] != res_z_)
                throw std::runtime_error("o_f must have shape (27, res_x, res_y, res_z)");
            const size_t bytes = sizeof(float) * 27 * static_cast<size_t>(num_cells_);
            ck(cudaMemcpy(bf.ptr, d_o_f_, bytes, cudaMemcpyDeviceToHost), "D2H o_f");
        }

        ~LbmD3Q27()
        {
            release();
            cudaFree(d_par_f_);
            cudaFree(d_o_f_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        long long num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float omega_plus_ = 0.0f, omega_minus_ = 0.0f;

        // Input device buffer, laid out exactly as par_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_f_ = nullptr;

        // Output device buffer, laid out exactly as o_f: float32,
        // (27, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_f_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            p_.rx = res_x_;
            p_.ry = res_y_;
            p_.rz = res_z_;
            p_.ncell = num_cells_;
            p_.wp = omega_plus_;
            p_.wm = omega_minus_;
        }

        void compute()
        {
            dim3 grid((p_.rz + kTZ - 1) / kTZ, p_.ry, p_.rx);
            if (p_.rz <= kTZ && p_.rz % 32 == 0)
                k_step<true><<<grid, kTZ>>>(d_par_f_, d_o_f_, p_);
            else
                k_step<false><<<grid, kTZ>>>(d_par_f_, d_o_f_, p_);
            ck(cudaGetLastError(), "lbm step");
        }

        void release() {}

        Par p_{};
    };

} // namespace ref_impl

PYBIND11_MODULE(lbm_d3q27_ref, m)
{
    m.doc() = "pybind11 + CUDA: one D3Q27 lattice Boltzmann simulation step";

    py::class_<ref_impl::LbmD3Q27>(m, "LbmD3Q27")
        .def(py::init<>())
        .def("input", &ref_impl::LbmD3Q27::input,
             py::arg("par_f"), py::arg("omega_plus"), py::arg("omega_minus"),
             "Input the distribution functions par_f and the two relaxation "
             "rates omega_plus and omega_minus, copy the array to the device, "
             "keep the scalars, and allocate.")
        .def("exec", &ref_impl::LbmD3Q27::exec,
             "Run one LBM simulation step on the GPU and return the GPU time in "
             "milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::LbmD3Q27::output,
             py::arg("o_f"),
             "Output the stepped distributions back into a numpy array.");
}
