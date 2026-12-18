#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace ref_impl
{

    // One fused kernel does all four stages. Each block owns a TY x TZ tile of
    // (y, z) columns and marches along x, keeping three x-planes of phi (with a
    // one-cell y/z halo) in shared memory as a rolling window. For each plane
    // it forms phi = sum_i h_i (stage 1), then for the middle plane it takes
    // the lattice Laplacian of phi from shared memory and the chemical
    // potential (stage 2), collides each cell's distributions (stage 3) and
    // pushes them to their neighbours in the output (stage 4). phi therefore
    // never touches global memory; the collision re-reads the plane of h whose
    // moments were taken one iteration earlier, which is still in L2, so DRAM
    // sees each input value read once and each output value written once.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    constexpr int TY = 8;  // tile rows along y
    constexpr int TZ = 64; // tile columns along z (the contiguous axis)
    constexpr int HALO_Y = TY + 2, HALO_Z = TZ + 2, HALO_N = HALO_Y * HALO_Z;

    // D3Q19 lattice, numbered as in the task description.
    __constant__ int d_cx[19] = {0, 1,-1, 0, 0, 0, 0,  1,-1, 1,-1,  1,-1, 1,-1,  0, 0, 0, 0};
    __constant__ int d_cy[19] = {0, 0, 0, 1,-1, 0, 0,  1,-1,-1, 1,  0, 0, 0, 0,  1,-1, 1,-1};
    __constant__ int d_cz[19] = {0, 0, 0, 0, 0, 1,-1,  0, 0, 0, 0,  1,-1,-1, 1,  1,-1,-1, 1};
    __constant__ float d_w[19] = {1.f / 3.f,
                                  1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f, 1.f / 18.f,
                                  1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f,
                                  1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f, 1.f / 36.f};

    struct D { int nx, ny, nz; };

    __device__ __forceinline__ size_t lin(int i, int j, int k, D d)
    {
        return ((size_t)i * d.ny + j) * d.nz + k;
    }
    // Periodic wrap of a coordinate at most one period outside [0, n).
    __device__ __forceinline__ int wrap(int a, int n)
    {
        return a < 0 ? a + n : (a >= n ? a - n : a);
    }

    // phi at linear cell index o: the zeroth moment of its distributions.
    __device__ __forceinline__ float moment(const float *__restrict__ h, size_t o, size_t n)
    {
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 19; ++q) s += __ldg(&h[q * n + o]);
        return s;
    }

    // Chemical potential; acc_diff = sum_i w_i (phi(x + c_i) - phi(x)).
    __device__ __forceinline__ float chem(float p, float acc_diff, float beta, float kappa)
    {
        return 4.f * beta * p * (p - 1.f) * (p - 0.5f) - kappa * (6.f * acc_diff);
    }

    __device__ __forceinline__ float equil(int q, float p, float m, float eta,
                                           float ux, float uy, float uz)
    {
        if (q == 0) return p + (d_w[0] - 1.f) * eta * m;
        float cu = d_cx[q] * ux + d_cy[q] * uy + d_cz[q] * uz;
        return d_w[q] * (eta * m + 3.f * p * cu);
    }

    __global__ __launch_bounds__(TY *TZ, 1) void k_step(const float *__restrict__ h,
                                                        const float *__restrict__ u, D d,
                                                        float eta, float tau, float beta,
                                                        float kappa, float *__restrict__ out)
    {
        __shared__ float sph[3][HALO_N];

        const size_t n = (size_t)d.nx * d.ny * d.nz;
        const int tz = threadIdx.x, ty = threadIdx.y;
        const int tid = ty * TZ + tz;
        const int y0 = blockIdx.x * TY, z0 = blockIdx.y * TZ;
        const int y = y0 + ty, z = z0 + tz;
        const bool live = (y < d.ny) && (z < d.nz);
        const float itau = 1.f / tau;

        // Fill shared plane dst with phi of x-plane xw: the tile's own cells,
        // then the halo ring. Where a tile overhangs the grid, the slot one
        // past the last cell holds the wrapped neighbour; slots further out
        // are read only by threads that are not live, so their coordinates
        // are just clamped to stay inside the grid.
        const int yo = wrap(min(y, d.ny), d.ny), zo = wrap(min(z, d.nz), d.nz);
        auto plane = [&](int xw, int dst)
        {
            sph[dst][(ty + 1) * HALO_Z + (tz + 1)] = moment(h, lin(xw, yo, zo, d), n);
            for (int r = tid; r < HALO_N; r += TY * TZ)
            {
                int hy = r / HALO_Z - 1, hz = r % HALO_Z - 1;
                if (hy >= 0 && hy < TY && hz >= 0 && hz < TZ) continue;
                int yy = wrap(min(y0 + hy, d.ny), d.ny), zz = wrap(min(z0 + hz, d.nz), d.nz);
                sph[dst][r] = moment(h, lin(xw, yy, zz, d), n);
            }
        };

        int p0 = 0, p1 = 1, p2 = 2;
        plane(wrap(-1, d.nx), p0);
        plane(0, p1);

        for (int x = 0; x < d.nx; ++x)
        {
            plane(x + 1 == d.nx ? 0 : x + 1, p2);
            __syncthreads();

            if (live)
            {
                int c = (ty + 1) * HALO_Z + (tz + 1);
                float p = sph[p1][c];
                float acc = 0.f;
#pragma unroll
                for (int q = 1; q < 19; ++q)
                {
                    int pl = d_cx[q] == 0 ? p1 : (d_cx[q] > 0 ? p2 : p0);
                    acc += d_w[q] * (sph[pl][c + d_cy[q] * HALO_Z + d_cz[q]] - p);
                }
                float m = chem(p, acc, beta, kappa);
                size_t o = lin(x, y, z, d);
                float ux = __ldg(&u[o]), uy = __ldg(&u[n + o]), uz = __ldg(&u[2 * n + o]);
#pragma unroll
                for (int q = 0; q < 19; ++q)
                {
                    float hi = __ldg(&h[q * n + o]);
                    float he = equil(q, p, m, eta, ux, uy, uz);
                    int a = wrap(x + d_cx[q], d.nx), b = wrap(y + d_cy[q], d.ny),
                        cc = wrap(z + d_cz[q], d.nz);
                    __stcs(&out[q * n + lin(a, b, cc, d)], hi - (hi - he) * itau);
                }
            }
            __syncthreads();
            int t = p0; p0 = p1; p1 = p2; p2 = t;
        }
    }

    class CahnHilliard
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_h,
                   py::array_t<float, py::array::c_style> par_u,
                   float tau_phi, float mobility, float beta, float kappa)
        {
            auto bh = par_h.request(), bu = par_u.request();
            if (bh.ndim != 4 || bh.shape[0] != 19)
                throw std::runtime_error("par_h must have shape (19, res_x, res_y, res_z)");
            if (bu.ndim != 4 || bu.shape[0] != 3)
                throw std::runtime_error("par_u must have shape (3, res_x, res_y, res_z)");
            for (int a = 0; a < 3; ++a)
                if (bu.shape[1 + a] != bh.shape[1 + a])
                    throw std::runtime_error("par_h and par_u disagree on the resolution");
            res_x_ = static_cast<int>(bh.shape[1]);
            res_y_ = static_cast<int>(bh.shape[2]);
            res_z_ = static_cast<int>(bh.shape[3]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            tau_phi_ = tau_phi;
            mobility_ = mobility;
            beta_ = beta;
            kappa_ = kappa;

            ck(cudaMalloc(&d_par_h_, sizeof(float) * 19 * num_cells_), "cudaMalloc par_h");
            ck(cudaMalloc(&d_par_u_, sizeof(float) * 3 * num_cells_), "cudaMalloc par_u");
            ck(cudaMalloc(&d_o_h_, sizeof(float) * 19 * num_cells_), "cudaMalloc o_h");
            ck(cudaMemcpy(d_par_h_, bh.ptr, sizeof(float) * 19 * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_h");
            ck(cudaMemcpy(d_par_u_, bu.ptr, sizeof(float) * 3 * num_cells_,
                          cudaMemcpyHostToDevice), "H2D par_u");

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
        // array of shape (19, res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> o_h)
        {
            auto b = o_h.request();
            if (b.ndim != 4 || b.shape[0] != 19 || b.shape[1] != res_x_ ||
                b.shape[2] != res_y_ || b.shape[3] != res_z_)
                throw std::runtime_error("o_h must have shape (19, res_x, res_y, res_z)");
            ck(cudaMemcpy(b.ptr, d_o_h_, sizeof(float) * 19 * num_cells_,
                          cudaMemcpyDeviceToHost), "D2H o_h");
        }

        ~CahnHilliard()
        {
            release();
            cudaFree(d_par_h_);
            cudaFree(d_par_u_);
            cudaFree(d_o_h_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float tau_phi_ = 0.0f, mobility_ = 0.0f, beta_ = 0.0f, kappa_ = 0.0f;

        // Input device buffer, laid out exactly as par_h: float32,
        // (19, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_h_ = nullptr;
        // Input device buffer, laid out exactly as par_u: float32,
        // (3, res_x, res_y, res_z), row-major. compute() may overwrite it.
        float *d_par_u_ = nullptr;

        // Output device buffer, laid out exactly as o_h: float32,
        // (19, res_x, res_y, res_z), row-major. compute() writes the result
        // here.
        float *d_o_h_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            d_.nx = res_x_; d_.ny = res_y_; d_.nz = res_z_;
            eta_ = 3.f * mobility_ / (tau_phi_ - 0.5f);
        }

        void compute()
        {
            dim3 blk(TZ, TY, 1);
            dim3 grd((d_.ny + TY - 1) / TY, (d_.nz + TZ - 1) / TZ, 1);
            k_step<<<grd, blk>>>(d_par_h_, d_par_u_, d_, eta_, tau_phi_, beta_, kappa_, d_o_h_);
            ck(cudaGetLastError(), "k_step");
        }

        void release() {}

        D d_ = {0, 0, 0};
        float eta_ = 0.f;
    };

} // namespace ref_impl

PYBIND11_MODULE(cahn_hilliard_ref, m)
{
    m.doc() = "pybind11 + CUDA: one Cahn-Hilliard phase-field step of a two-phase D3Q19 LBM solver";

    py::class_<ref_impl::CahnHilliard>(m, "CahnHilliard")
        .def(py::init<>())
        .def("input", &ref_impl::CahnHilliard::input,
             py::arg("par_h"), py::arg("par_u"), py::arg("tau_phi"),
             py::arg("mobility"), py::arg("beta"), py::arg("kappa"),
             "Input the phase-field distributions par_h and the velocity field"
             " par_u and the scalar parameters, copy the arrays to the device,"
             " keep the scalars, and allocate.")
        .def("exec", &ref_impl::CahnHilliard::exec,
             "Run one full phase-field step on the GPU and return its GPU time "
             "in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::CahnHilliard::output,
             py::arg("o_h"),
             "Output the stepped distributions back into a numpy array of "
             "shape (19, res_x, res_y, res_z).");
}
