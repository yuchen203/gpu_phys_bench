#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>
#include <algorithm>

namespace py = pybind11;

namespace ref_impl
{

    // Interpolates a MAC grid back onto particles with a linear kernel -- the
    // grid-to-particle half of an APIC step. A particle takes its velocity off
    // the grid in the ordinary way and, alongside it, the affine state B: the
    // same weighted sum, weighted again by where each node sits relative to the
    // particle. There is no blend and no second grid; the affine state is what
    // carries the detail a plain PIC transfer loses.
    //
    // --- input format ------------------------------------------------------
    // par_p is float32, C-contiguous and of shape (3, num_particles), so a
    // component runs contiguously over particles. Row 0 is the x component,
    // row 1 y, row 2 z. The particle count is inferred from its shape.
    //
    //   par_p[c, n]  position of particle n along axis c, in physical units
    //
    // The grid is three float32 face-centered fields, which hold their samples
    // at different places:
    //
    //   u_x  shape (res_x+1, res_y, res_z)   offset (0.0, 0.5, 0.5)
    //   u_y  shape (res_x, res_y+1, res_z)   offset (0.5, 0.0, 0.5)
    //   u_z  shape (res_x, res_y, res_z+1)   offset (0.5, 0.5, 0.0)
    //
    // The cell resolution is inferred from those shapes. The physical domain
    // length len_y comes alongside them, and the grid spacing follows as
    // ds = len_y / res_y, with x and z assumed to share that spacing, so
    // dividing a position by ds puts it in grid units. Apply a field's own
    // offset to the grid-unit position before computing the interpolation
    // weights, so the 2x2x2 stencil is the one surrounding the particle in that
    // field's index space.
    //
    // --- the transfer ------------------------------------------------------
    // Over each field's own stencil,
    //
    //     v_p^r    = sum of  w * v_node^r
    //     B[r][d]  = sum of  w * v_node^r * ( x_node - x_p )_d
    //
    // with the displacement running from the particle to the node, in physical
    // units. Node (i, j, k) of u_x sits at ds * (i, j + 0.5, k + 0.5), and
    // likewise for the other two fields with their own offsets.
    //
    // Because the three components come from three different fields, row r of B
    // is built entirely from field r -- its weights, its node velocities and the
    // displacements to its nodes. One particle uses three stencils and three
    // sets of displacements, one per row, and no part of row r touches any other
    // field.
    //
    // --- output format -----------------------------------------------------
    // Two float32 arrays: o_u of shape (3, num_particles) holding the
    // interpolated velocity in the same component-major layout as par_p, and
    // o_b of shape (3, 3, num_particles) holding the affine state, o_b[r, d, n]
    // being row r and column d of particle n's matrix. Nothing is written to
    // disk: the caller supplies the destination arrays and output() fills them.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

    // Each field is repacked into bricks of 16 x 4 x 4 nodes (x, y, z; z fastest
    // inside a brick) so a particle's 2x2x2 stencil usually falls in one or two
    // cache lines, then gathered one field at a time.
    constexpr int TX = 4, TY = 2, TZ = 2;
    constexpr int VX = 1 << TX, VY = 1 << TY, VZ = 1 << TZ, VT = 1 << (TX + TY + TZ);
    constexpr int kBlock = 384;   // gather block: one per SM, 12 warps; more resident warps thrash L1/L2

    // Copies an (nx, ny, nz) C-contiguous field into brick order, zero padding
    // the partial bricks. One block of VT threads per brick.
    __global__ void pack_tiles(const float *src, float *dst, int nx, int ny, int nz)
    {
        const int ay = (ny + VY - 1) >> TY, az = (nz + VZ - 1) >> TZ;
        const int count = ((nx + VX - 1) >> TX) * ay * az;
        for (int tile = blockIdx.x; tile < count; tile += gridDim.x)
        {
            const int t = threadIdx.x;
            const int i = (tile / (ay * az)) * VX + ((t >> (TY + TZ)) & (VX - 1));
            const int j = ((tile / az) % ay) * VY + ((t >> TZ) & (VY - 1));
            const int k = (tile % az) * VZ + (t & (VZ - 1));
            dst[tile * VT + t] = (i < nx && j < ny && k < nz) ? __ldcs(src + (i * ny + j) * nz + k) : 0.0f;
        }
    }

    // Trilinear value of the 2x2x2 stencil at (fx, fy, fz) and, per axis d, the
    // difference between the two faces of the stencil perpendicular to d, each
    // face interpolated over the other two axes. The B entry for axis d is
    // ds * f_d * (1 - f_d) times that difference.
    struct Sample
    {
        float v;
        float dx, dy, dz;
    };

    __device__ __forceinline__ Sample
    sample_field(const float *__restrict__ f, int base, int sx, int sy, int sk,
                 float fx, float fy, float fz)
    {
        const float *p0 = f + base;
        const float *p1 = p0 + sy;
        const float *q0 = p0 + sx;
        const float *q1 = q0 + sy;
        float v000, v001, v010, v011, v100, v101, v110, v111;
        if (((((base | sx) | sy) & 1) == 0) && sk == 1)
        {
            float2 a = __ldg((const float2 *)p0);
            float2 b = __ldg((const float2 *)p1);
            float2 c = __ldg((const float2 *)q0);
            float2 d = __ldg((const float2 *)q1);
            v000 = a.x; v001 = a.y;
            v010 = b.x; v011 = b.y;
            v100 = c.x; v101 = c.y;
            v110 = d.x; v111 = d.y;
        }
        else
        {
            v000 = __ldg(p0);     v001 = __ldg(p0 + sk);
            v010 = __ldg(p1);     v011 = __ldg(p1 + sk);
            v100 = __ldg(q0);     v101 = __ldg(q0 + sk);
            v110 = __ldg(q1);     v111 = __ldg(q1 + sk);
        }

        float c00 = fmaf(fz, v001 - v000, v000);
        float c01 = fmaf(fz, v011 - v010, v010);
        float c10 = fmaf(fz, v101 - v100, v100);
        float c11 = fmaf(fz, v111 - v110, v110);

        float c0 = fmaf(fy, c01 - c00, c00);
        float c1 = fmaf(fy, c11 - c10, c10);

        Sample s;
        s.v = fmaf(fx, c1 - c0, c0);
        s.dx = c1 - c0;

        float e0 = fmaf(fx, c10 - c00, c00);
        float e1 = fmaf(fx, c11 - c01, c01);
        s.dy = e1 - e0;

        float k0a = fmaf(fy, v010 - v000, v000);
        float k0b = fmaf(fy, v110 - v100, v100);
        float k1a = fmaf(fy, v011 - v001, v001);
        float k1b = fmaf(fy, v111 - v101, v101);
        float k0 = fmaf(fx, k0b - k0a, k0a);
        float k1 = fmaf(fx, k1b - k1a, k1a);
        s.dz = k1 - k0;

        return s;
    }

    // Samples the bricked field at stencil corner (i, j, k); the strides to the
    // +1 neighbours jump to the next brick at a brick's last row.
    __device__ __forceinline__ Sample
    sample_tiled(const float *f, int i, int j, int k, int ny, int nz, float x, float y, float z)
    {
        const int ay = (ny + VY - 1) >> TY, az = (nz + VZ - 1) >> TZ;
        const int a = i & (VX - 1), b = j & (VY - 1), c = k & (VZ - 1);
        const int tile = ((i >> TX) * ay + (j >> TY)) * az + (k >> TZ);
        const int base = tile * VT + (a << (TY + TZ)) + (b << TZ) + c;
        const int sx = a < VX - 1 ? VY * VZ : ay * az * VT - (VX - 1) * VY * VZ;
        const int sy = b < VY - 1 ? VZ : az * VT - (VY - 1) * VZ;
        const int sk = c < VZ - 1 ? 1 : VT - (VZ - 1);
        return sample_field(f, base, sx, sy, sk, x, y, z);
    }

    // Row Field of the transfer: o_u[Field] and o_b[Field][0..2] from the
    // bricked field Field, whose node (i, j, k) sits at grid-unit position
    // (i, j, k) + that field's offset.
    template <int Field>
    __global__ void __launch_bounds__(kBlock)
    g2p_field(const float *p, const float *f, float *ou, float *ob,
              int n, float inv_ds, float ds, int ny, int nz)
    {
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x)
        {
            float x = __fmul_rn(__ldg(p + idx), inv_ds) - (Field == 0 ? 0.0f : 0.5f);
            float y = __fmul_rn(__ldg(p + n + idx), inv_ds) - (Field == 1 ? 0.0f : 0.5f);
            float z = __fmul_rn(__ldg(p + 2 * n + idx), inv_ds) - (Field == 2 ? 0.0f : 0.5f);
            const float bx = floorf(x), by = floorf(y), bz = floorf(z);
            x -= bx; y -= by; z -= bz;
            const Sample s = sample_tiled(f, int(bx), int(by), int(bz), ny, nz, x, y, z);
            __stcs(ou + Field * n + idx, s.v);
            __stcs(ob + (3 * Field + 0) * n + idx, ds * x * (1.0f - x) * s.dx);
            __stcs(ob + (3 * Field + 1) * n + idx, ds * y * (1.0f - y) * s.dy);
            __stcs(ob + (3 * Field + 2) * n + idx, ds * z * (1.0f - z) * s.dz);
        }
    }

    class G2pApic
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> par_p,
                   py::array_t<float, py::array::c_style> u_x,
                   py::array_t<float, py::array::c_style> u_y,
                   py::array_t<float, py::array::c_style> u_z,
                   float len_y)
        {
            auto bp = par_p.request();
            auto bx = u_x.request(), by = u_y.request(), bz = u_z.request();
            if (bp.ndim != 2 || bp.shape[0] != 3)
                throw std::runtime_error("par_p must have shape (3, num_particles)");
            if (bx.ndim != 3 || bx.shape[0] < 2 || bx.shape[1] < 1 || bx.shape[2] < 1)
                throw std::runtime_error("u_x must have shape (res_x+1, res_y, res_z)");
            num_particles_ = static_cast<int>(bp.shape[1]);
            res_x_ = static_cast<int>(bx.shape[0]) - 1;
            res_y_ = static_cast<int>(bx.shape[1]);
            res_z_ = static_cast<int>(bx.shape[2]);
            if (by.ndim != 3 || by.shape[0] != res_x_ || by.shape[1] != res_y_ + 1 ||
                by.shape[2] != res_z_)
                throw std::runtime_error("u_y must have shape (res_x, res_y+1, res_z)");
            if (bz.ndim != 3 || bz.shape[0] != res_x_ || bz.shape[1] != res_y_ ||
                bz.shape[2] != res_z_ + 1)
                throw std::runtime_error("u_z must have shape (res_x, res_y, res_z+1)");
            len_y_ = len_y;

            const size_t pbytes = sizeof(float) * 3 * num_particles_;
            const size_t xbytes = sizeof(float) * (res_x_ + 1) * res_y_ * res_z_;
            const size_t ybytes = sizeof(float) * res_x_ * (res_y_ + 1) * res_z_;
            const size_t zbytes = sizeof(float) * res_x_ * res_y_ * (res_z_ + 1);
            ck(cudaMalloc(&d_par_p_, pbytes), "cudaMalloc par_p");
            ck(cudaMalloc(&d_u_x_, xbytes), "cudaMalloc u_x");
            ck(cudaMalloc(&d_u_y_, ybytes), "cudaMalloc u_y");
            ck(cudaMalloc(&d_u_z_, zbytes), "cudaMalloc u_z");
            ck(cudaMalloc(&d_o_u_, pbytes), "cudaMalloc o_u");
            ck(cudaMalloc(&d_o_b_, 3 * pbytes), "cudaMalloc o_b");
            ck(cudaMemcpy(d_par_p_, bp.ptr, pbytes, cudaMemcpyHostToDevice), "H2D par_p");
            ck(cudaMemcpy(d_u_x_, bx.ptr, xbytes, cudaMemcpyHostToDevice), "H2D u_x");
            ck(cudaMemcpy(d_u_y_, by.ptr, ybytes, cudaMemcpyHostToDevice), "H2D u_y");
            ck(cudaMemcpy(d_u_z_, bz.ptr, zbytes, cudaMemcpyHostToDevice), "H2D u_z");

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
        // arrays, of shape (3, num_particles) and (3, 3, num_particles).
        void output(py::array_t<float, py::array::c_style> o_u,
                    py::array_t<float, py::array::c_style> o_b)
        {
            auto bu = o_u.request(), bb = o_b.request();
            if (bu.ndim != 2 || bu.shape[0] != 3 || bu.shape[1] != num_particles_)
                throw std::runtime_error("o_u must have shape (3, num_particles)");
            if (bb.ndim != 3 || bb.shape[0] != 3 || bb.shape[1] != 3 ||
                bb.shape[2] != num_particles_)
                throw std::runtime_error("o_b must have shape (3, 3, num_particles)");
            const size_t bytes = sizeof(float) * 3 * num_particles_;
            ck(cudaMemcpy(bu.ptr, d_o_u_, bytes, cudaMemcpyDeviceToHost), "D2H o_u");
            ck(cudaMemcpy(bb.ptr, d_o_b_, 3 * bytes, cudaMemcpyDeviceToHost), "D2H o_b");
        }

        ~G2pApic()
        {
            release();
            cudaFree(d_par_p_);
            cudaFree(d_u_x_);
            cudaFree(d_u_y_);
            cudaFree(d_u_z_);
            cudaFree(d_o_u_);
            cudaFree(d_o_b_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int num_particles_ = 0;
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        float len_y_ = 0.0f;

        // Input device buffer, laid out exactly as par_p: float32,
        // (3, num_particles), row-major. compute() may overwrite it.
        float *d_par_p_ = nullptr;

        // Input device buffers, laid out exactly as u_x, u_y and u_z: float32,
        // row-major, (res_x+1, res_y, res_z), (res_x, res_y+1, res_z) and
        // (res_x, res_y, res_z+1). compute() may overwrite them.
        float *d_u_x_ = nullptr;
        float *d_u_y_ = nullptr;
        float *d_u_z_ = nullptr;

        // Output device buffers, laid out exactly as o_u and o_b: float32,
        // (3, num_particles) and (3, 3, num_particles), row-major. compute()
        // writes the result here.
        float *d_o_u_ = nullptr;
        float *d_o_b_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            ds_ = len_y_ / (float)res_y_;
            int dev = 0;
            ck(cudaGetDevice(&dev), "cudaGetDevice");
            ck(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, dev),
               "query SM count");
            auto tiled_count = [](int x, int y, int z)
            { return size_t((x + VX - 1) >> TX) * ((y + VY - 1) >> TY) * ((z + VZ - 1) >> TZ) * VT; };
            const size_t scratch = std::max({tiled_count(res_x_ + 1, res_y_, res_z_),
                                             tiled_count(res_x_, res_y_ + 1, res_z_),
                                             tiled_count(res_x_, res_y_, res_z_ + 1)});
            ck(cudaMalloc(&d_tiled_, scratch * sizeof(float)), "cudaMalloc tiled grid");
        }

        void compute()
        {
            const int n = num_particles_, rx = res_x_, ry = res_y_, rz = res_z_;
            const int grid = std::min(sm_count_, (n + kBlock - 1) / kBlock);
            if (grid <= 0)
                return;
            ck(cudaFuncSetAttribute(g2p_field<0>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxL1), "carveout x");
            ck(cudaFuncSetAttribute(g2p_field<1>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxL1), "carveout y");
            ck(cudaFuncSetAttribute(g2p_field<2>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxL1), "carveout z");
            const float inv_ds = 1.0f / ds_;
            pack_tiles<<<4096, VT>>>(d_u_x_, d_tiled_, rx + 1, ry, rz);
            g2p_field<0><<<grid, kBlock>>>(d_par_p_, d_tiled_, d_o_u_, d_o_b_, n, inv_ds, ds_, ry, rz);
            pack_tiles<<<4096, VT>>>(d_u_y_, d_tiled_, rx, ry + 1, rz);
            g2p_field<1><<<grid, kBlock>>>(d_par_p_, d_tiled_, d_o_u_, d_o_b_, n, inv_ds, ds_, ry + 1, rz);
            pack_tiles<<<4096, VT>>>(d_u_z_, d_tiled_, rx, ry, rz + 1);
            g2p_field<2><<<grid, kBlock>>>(d_par_p_, d_tiled_, d_o_u_, d_o_b_, n, inv_ds, ds_, ry, rz + 1);
        }

        void release()
        {
            cudaFree(d_tiled_);
            d_tiled_ = nullptr;
        }

        float *d_tiled_ = nullptr;
        int sm_count_ = 1;
        float ds_ = 1.0f;
    };

} // namespace ref_impl

PYBIND11_MODULE(g2p_apic_ref, m)
{
    m.doc() = "pybind11 + CUDA: APIC grid-to-particle transfer from a MAC grid";

    py::class_<ref_impl::G2pApic>(m, "G2pApic")
        .def(py::init<>())
        .def("input", &ref_impl::G2pApic::input,
             py::arg("par_p"), py::arg("u_x"), py::arg("u_y"), py::arg("u_z"),
             py::arg("len_y"),
             "Input the particle positions par_p and the MAC velocity fields "
             "u_x, u_y, u_z and len_y (ds = len_y / res_y), copy the arrays to"
             " the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::G2pApic::exec,
             "Run the grid-to-particle transfer on the GPU and return its GPU "
             "time in milliseconds (measured with CUDA events around compute()).")
        .def("output", &ref_impl::G2pApic::output,
             py::arg("o_u"), py::arg("o_b"),
             "Output the interpolated particle velocity and the affine state "
             "back into numpy arrays.");
}
