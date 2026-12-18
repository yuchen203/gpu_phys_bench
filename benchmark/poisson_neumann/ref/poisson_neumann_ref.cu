#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace ref_impl
{

    // Solves a Poisson-type system A x = b on a uniform cell-centered grid of
    // shape (res_x, res_y, res_z), with a preconditioned Conjugate Gradient
    // iteration starting from a zero initial guess. Only a subset of the cells
    // are active degrees of freedom; the rest carry no equation.
    //
    // --- input format ------------------------------------------------------
    // Every array is 3D of shape (res_x, res_y, res_z), where [i, j, k] is the
    // cell at spatial index (x, y, z). The resolution is inferred from the
    // shapes; all six arrays must agree. a_diag, a_x, a_y, a_z and b are
    // float32; is_dof is bool.
    //
    //   a_diag[i,j,k]  the diagonal entry of A at cell (i, j, k)
    //   a_x[i,j,k]     the matrix entry coupling (i, j, k) to (i+1, j, k)
    //   a_y[i,j,k]     the matrix entry coupling (i, j, k) to (i, j+1, k)
    //   a_z[i,j,k]     the matrix entry coupling (i, j, k) to (i, j, k+1)
    //   b[i,j,k]       the right-hand side
    //   is_dof[i,j,k]  true when the cell is an active degree of freedom
    //
    // A is symmetric, so the entry coupling (i, j, k) to (i-1, j, k) is
    // a_x[i-1, j, k], and likewise along y and z. A coupling whose neighbour
    // would fall outside the grid is absent from the system: its entry, at the
    // last index along that axis, is present in the array but zero.
    //
    // Sign convention: a_x, a_y and a_z hold the actual signed matrix entries,
    // not positive coupling magnitudes. For the standard discrete Poisson
    // operator the off-diagonals are negative (e.g. -1 on a unit grid for an
    // interior face) and the diagonal is positive, so
    //
    //   (A x)[I] = a_diag[I] * x[I] + sum over neighbours of a_off * x[nbr]
    //
    // with a plus sign in front of the off-diagonal sum.
    //
    // Cells where is_dof is false hold no unknown: their row is not part of the
    // system, and they contribute nothing to an active cell's equation.
    //
    // --- pure Neumann boundary conditions -----------------------------------
    // The normal derivative is zero on every boundary, both at the edge of the
    // grid and at the interface with inactive cells. That makes every active
    // row sum to zero, up to FP32 rounding: a cell's diagonal is the sum of the
    // magnitudes of the couplings it keeps, so on a unit grid a cell with six
    // active neighbours has a_diag = 6 while a cell with three has a_diag = 3.
    // Where a coupling is dropped the diagonal drops with it -- a dropped
    // coupling means no flux across that face, not a known value beyond it.
    //
    // Since no boundary prescribes a value, A is singular: it annihilates any
    // function that is constant on the active set. The active cells form a
    // single connected component, so that null space is exactly
    // one-dimensional, spanned by the vector that is 1 on active cells and 0
    // elsewhere. Two things follow:
    //
    //   - b is compatible: it sums to zero over the active cells, so a solution
    //     exists. It is only compatible to within floating-point rounding, and
    //     the resulting component along the null space must not be allowed to
    //     grow as the iteration proceeds.
    //   - x is determined only up to an additive constant, which is why the
    //     output below is pinned to a particular representative.
    //
    // --- output format -----------------------------------------------------
    // One float32 array of the same shape (res_x, res_y, res_z) holding the
    // solution x, normalized to have zero mean over the active cells. The value
    // at every cell where is_dof is false must be set to zero. Nothing is
    // written to disk: the caller supplies the destination array and output()
    // fills it.

    // Throws a Python exception for a failed CUDA call.
    inline void ck(cudaError_t e, const char *what)
    {
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }

// Reference solver: multigrid-preconditioned conjugate gradients on an 8^3-tiled copy of the
// singular (pure Neumann) system, the right-hand side and every residual kept mean-free over
// the active cells so the null-space component cannot grow, and the solution shifted to zero
// mean at the end. The grid is padded with inactive cells to whole tiles, and to a tile count that
// halves cleanly down the levels; each coarse level is a Galerkin-style aggregation of the
// finer one (2x2x2 cells, weight 1/8). A V-cycle smooths with red-black Gauss-Seidel inside
// each tile, fused with the restriction on the way down and with the prolongation (and the
// z . r reduction) on the way up; levels 1..kDeepestRepeatLevel repeat their coarse-grid
// correction kCoarseCycles times, and the coarsest level is smoothed by one cooperative
// kernel. CG stops when the recurrence residual is below tol and the true residual of the
// returned (zero-mean) x, computed on the input arrays, confirms it; otherwise it restarts from
// that residual.

__host__ __device__ __forceinline__ int TileIjkToIdx(int3 _dim, int3 _ijk)
{
    return _ijk.x * _dim.y * _dim.z + _ijk.y * _dim.z + _ijk.z;
}
__host__ __device__ __forceinline__ int3 TileIdxToIjk(int3 _dim, int _idx)
{
    return { _idx / (_dim.y * _dim.z), (_idx / _dim.z) % _dim.y, _idx % _dim.z };
}

__host__ __device__ __forceinline__ int VoxelIjkToIdx(int3 _ijk)
{
    return _ijk.x * 64 + _ijk.y * 8 + _ijk.z;
}
__host__ __device__ __forceinline__ int3 VoxelIdxToIjk(int _idx)
{
    return { _idx / 64, (_idx / 8) % 8, _idx % 8 };
}

__host__ __device__ __forceinline__ int IjkToIdx(int3 _tile_dim, int3 _ijk)
{
    int3 tile_ijk = { _ijk.x >> 3, _ijk.y >> 3, _ijk.z >> 3 };
    int3 voxel_ijk = { _ijk.x - tile_ijk.x * 8, _ijk.y - tile_ijk.y * 8, _ijk.z - tile_ijk.z * 8 };
    int tile_idx = tile_ijk.x * _tile_dim.y * _tile_dim.z + tile_ijk.y * _tile_dim.z + tile_ijk.z;
    int voxel_idx = voxel_ijk.x * 64 + voxel_ijk.y * 8 + voxel_ijk.z;
    return tile_idx * 512 + voxel_idx;
}

__host__ __device__ __forceinline__ int Prod(int3 _v)
{
    return _v.x * _v.y * _v.z;
}

// Packs the row-major (res_x, res_y, res_z) system into the solver's 8^3-tiled layout, one
// block per tile, and counts each tile's active cells; the padding beyond the grid becomes
// inactive cells with zero entries.
__global__ void PackTiledKernel(int3 _tile_dim, int3 _dim,
    const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z,
    const float* _b, const bool* _is_dof,
    float* _t_diag, float* _t_x, float* _t_y, float* _t_z, float* _t_b, char* _t_dof,
    float* _tile_count)
{
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);
    int t_id = threadIdx.x;
    float cnt[4];
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 v = VoxelIdxToIjk(voxel_idx);
        int3 c = { tile_ijk.x * 8 + v.x, tile_ijk.y * 8 + v.y, tile_ijk.z * 8 + v.z };
        int dst = tile_idx * 512 + voxel_idx;
        char d = 0;
        if (c.x < _dim.x && c.y < _dim.y && c.z < _dim.z) {
            size_t src = ((size_t)c.x * _dim.y + c.y) * _dim.z + c.z;
            _t_diag[dst] = _a_diag[src];
            _t_x[dst] = _a_x[src];
            _t_y[dst] = _a_y[src];
            _t_z[dst] = _a_z[src];
            _t_b[dst] = _b[src];
            d = _is_dof[src] ? 1 : 0;
        } else {
            _t_diag[dst] = 0.0f;
            _t_x[dst] = 0.0f;
            _t_y[dst] = 0.0f;
            _t_z[dst] = 0.0f;
            _t_b[dst] = 0.0f;
        }
        _t_dof[dst] = d;
        cnt[i] = d ? 1.0f : 0.0f;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(cnt);
    if (t_id == 0)
        _tile_count[tile_idx] = sum;
}

// Tiled solution -> row-major output, zero at every non-DoF cell.
__global__ void UnpackTiledKernel(int3 _tile_dim, int3 _dim, const float* _t_x,
    const char* _t_dof, float* _x)
{
    int n = _dim.x * _dim.y * _dim.z;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < n; r += gridDim.x * blockDim.x) {
        int k = r % _dim.z;
        int j = (r / _dim.z) % _dim.y;
        int i = r / (_dim.y * _dim.z);
        int t = IjkToIdx(_tile_dim, { i, j, k });
        _x[r] = _t_dof[t] ? _t_x[t] : 0.0f;
    }
}

// The true residual b - A x of the row-major solution x (zero off the DoFs), on the input
// arrays: written into the tiled _t_r, with each tile's sum of squares in _dot_buffer. One
// block of 128 threads per tile.
__global__ void TrueResidualKernel(int3 _tile_dim, int3 _dim, const float* _a_diag,
    const float* _a_x, const float* _a_y, const float* _a_z, const float* _b,
    const bool* _is_dof, const float* _x, float* _t_r, float* _dot_buffer)
{
    const int tile_idx = blockIdx.x;
    const int3 tile = TileIdxToIjk(_tile_dim, tile_idx);
    const int sx = _dim.y * _dim.z, sy = _dim.z;
    float sq[4];
    for (int q = 0; q < 4; q++) {
        const int voxel_idx = q * 128 + threadIdx.x;
        const int3 v = VoxelIdxToIjk(voxel_idx);
        const int i = tile.x * 8 + v.x, j = tile.y * 8 + v.y, k = tile.z * 8 + v.z;
        float res = 0.0f;
        if (i < _dim.x && j < _dim.y && k < _dim.z) {
            const int r = (i * _dim.y + j) * _dim.z + k;
            if (_is_dof[r]) {
                float ax = _a_diag[r] * _x[r];
                if (i + 1 < _dim.x) ax += _a_x[r] * _x[r + sx];
                if (i > 0)          ax += _a_x[r - sx] * _x[r - sx];
                if (j + 1 < _dim.y) ax += _a_y[r] * _x[r + sy];
                if (j > 0)          ax += _a_y[r - sy] * _x[r - sy];
                if (k + 1 < _dim.z) ax += _a_z[r] * _x[r + 1];
                if (k > 0)          ax += _a_z[r - 1] * _x[r - 1];
                res = _b[r] - ax;
            }
        }
        _t_r[tile_idx * 512 + voxel_idx] = res;
        sq[q] = res * res;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    const float sum = BlockReduce(temp_storage).Sum(sq);
    if (threadIdx.x == 0)
        _dot_buffer[tile_idx] = sum;
}

// A device buffer of `size_` elements.
template <typename T>
class CuMemory {
public:
    int size_;
    T* dev_ptr_ = nullptr;

    CuMemory() = delete;
    CuMemory(CuMemory const& _rhs) = delete;
    CuMemory<T>& operator=(CuMemory const& _rhs) = delete;
    explicit CuMemory(int _size) : size_(_size)
    {
        ck(cudaMalloc((void**)(&dev_ptr_), (size_t)size_ * sizeof(T)), "cudaMalloc");
    }
    ~CuMemory() { cudaFree((void*)dev_ptr_); }
    void ClearDevAsync(cudaStream_t _stream)
    {
        ck(cudaMemsetAsync((void*)dev_ptr_, 0, (size_t)size_ * sizeof(T), _stream),
           "cudaMemsetAsync");
    }
};

class Poisson {
public:
    int3 tile_dim_;
    std::shared_ptr<CuMemory<float>> x_;
    std::shared_ptr<CuMemory<char>> is_dof_;
    std::shared_ptr<CuMemory<float>> a_diag_;
    std::shared_ptr<CuMemory<float>> a_x_;
    std::shared_ptr<CuMemory<float>> a_y_;
    std::shared_ptr<CuMemory<float>> a_z_;
    std::shared_ptr<CuMemory<float>> b_;
    std::shared_ptr<CuMemory<float>> buffer_;

    std::shared_ptr<CuMemory<char>> tile_non_empty_;

    Poisson() = default;
    void Alloc(int3 _tile_dim);
    void MarkNonEmptyAsync(cudaStream_t _stream);

    void LaplacianDotAsync(std::shared_ptr<CuMemory<float>> _output, std::shared_ptr<CuMemory<float>> _dot_buffer, const std::shared_ptr<CuMemory<float>> _p_old, const std::shared_ptr<CuMemory<float>> _z, const std::shared_ptr<CuMemory<float>> _beta, bool _first, std::shared_ptr<CuMemory<float>> _p_out, cudaStream_t _stream) const;
    void GaussSeidelRestrictAsync(std::shared_ptr<CuMemory<float>> _coarse_b, cudaStream_t _stream);
    void ProlongGaussSeidelDotAsync(const std::shared_ptr<CuMemory<float>> _coarse_x, std::shared_ptr<CuMemory<float>> _dot_buffer, bool _do_dot, cudaStream_t _stream);
    void CoarsestGaussSeidelAsync(int _num_iter, cudaStream_t _stream);
    void ResidualRestrictAsync(std::shared_ptr<CuMemory<float>> _coarse_b, int3 _coarse_tile_dim, cudaStream_t _stream);

};

class AMGPCG {
public:
    int3 tile_dim_;
    int level_num_;

    static constexpr int kBottomSmoothing = 3;
    static constexpr int kCoarseCycles = 2;
    static constexpr int kDeepestRepeatLevel = 4;
    static constexpr int kMaxRestarts = 4;

    std::shared_ptr<CuMemory<float>> rTr_;
    std::shared_ptr<CuMemory<float>> sum_;
    std::shared_ptr<CuMemory<float>> mean_;
    std::shared_ptr<CuMemory<float>> n_dof_;
    std::shared_ptr<CuMemory<float>> old_zTr_;
    std::shared_ptr<CuMemory<float>> new_zTr_;
    std::shared_ptr<CuMemory<float>> pAp_;
    std::shared_ptr<CuMemory<float>> alpha_;
    std::shared_ptr<CuMemory<float>> beta_;

    std::shared_ptr<CuMemory<float>> x_;
    std::shared_ptr<CuMemory<float>> p_;
    std::shared_ptr<CuMemory<float>> p2_;
    std::shared_ptr<CuMemory<float>> Ap_;
    std::shared_ptr<CuMemory<float>> dot_buffer_;
    std::shared_ptr<CuMemory<char>> dot_tmp_;

    std::vector<Poisson> poisson_vector_;
    float* h_scalar_ = nullptr;  // pinned host copy of one device scalar

    AMGPCG() = default;
    AMGPCG(int3 _tile_dim, int _level_num);
    ~AMGPCG() { if (h_scalar_) cudaFreeHost(h_scalar_); }
    void Alloc(int3 _tile_dim, int _level_num);

    void BuildAsync(cudaStream_t _stream);

    void VcycleDotAsync(cudaStream_t _stream);
    void CycleAsync(int _l, cudaStream_t _stream);
    void DotSumAsync(std::shared_ptr<CuMemory<float>> _dst, cudaStream_t _stream);
    float FetchScalar(const std::shared_ptr<CuMemory<float>> _src, cudaStream_t _stream);
    int SolveToToleranceAsync(float _tol, int _max_iter, int3 _dim, const float* _a_diag,
        const float* _a_x, const float* _a_y, const float* _a_z, const float* _b,
        const bool* _is_dof, float* _x_out, cudaStream_t _stream);
    void DotTileAsync(std::shared_ptr<CuMemory<float>> _dst, const std::shared_ptr<CuMemory<float>> _src1,
        const std::shared_ptr<CuMemory<float>> _src2, cudaStream_t _stream);
    void XRUpdateRecenterDotAsync(std::shared_ptr<CuMemory<float>> _dot_dst, cudaStream_t _stream);
    void MeanAsync(const std::shared_ptr<CuMemory<float>> _src, cudaStream_t _stream);
    void RecenterAsync(std::shared_ptr<CuMemory<float>> _vec, cudaStream_t _stream);
};

void Poisson::Alloc(int3 _tile_dim)
{
    tile_dim_ = _tile_dim;

    int voxel_num = Prod(_tile_dim) * 512;
    x_ = std::make_shared<CuMemory<float>>(voxel_num);
    is_dof_ = std::make_shared<CuMemory<char>>(voxel_num);
    a_diag_ = std::make_shared<CuMemory<float>>(voxel_num);
    a_x_ = std::make_shared<CuMemory<float>>(voxel_num);
    a_y_ = std::make_shared<CuMemory<float>>(voxel_num);
    a_z_ = std::make_shared<CuMemory<float>>(voxel_num);
    b_ = std::make_shared<CuMemory<float>>(voxel_num);
    buffer_ = std::make_shared<CuMemory<float>>(voxel_num);

    int tile_num = Prod(_tile_dim);
    tile_non_empty_ = std::make_shared<CuMemory<char>>(tile_num);
}

__global__ void MarkNonEmptyKernel(char* _tile_non_empty, int3 _tile_dim, const char* _is_dof)
{
    int tile_idx = blockIdx.x;
    int t_id = threadIdx.x;
    for (int i = 0; i < 4; i++) {
        int idx = tile_idx * 512 + t_id + i * 128;
        if (_is_dof[idx]) {
            _tile_non_empty[tile_idx] = 1;
            return;
        }
    }
}

void Poisson::MarkNonEmptyAsync(cudaStream_t _stream)
{
    int tile_num = Prod(tile_dim_);
    char* tile_non_empty = tile_non_empty_->dev_ptr_;
    cudaMemsetAsync((void*)tile_non_empty, 0x00, tile_num, _stream);

    const char* is_dof = is_dof_->dev_ptr_;
    MarkNonEmptyKernel<<<tile_num, 128, 0, _stream>>>(tile_non_empty, tile_dim_, is_dof);
}

// Ap and each tile's part of p . Ap, for the CG direction p = z + beta p_old (p = z with
// _first), which is formed at each cell and neighbour it reads and written to _p_out.
__global__ void LaplacianDotKernel(float* _result, int3 _tile_dim, float* _dot_buffer, const float* _x,
    const float* _z, const float* _beta, int _first, float* _p_out, const char* _tile_non_empty, const char* _is_dof, const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z)
{
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);
    int t_id = threadIdx.x;

    char tile_non_empty = _tile_non_empty[tile_idx];
    if (tile_non_empty == 0)
        return;
    const float beta = _first ? 0.0f : _beta[0];
    auto PV = [&](int n) { return _first ? _z[n] : beta * _x[n] + _z[n]; };
    float mul[4];
    for (int i = 0; i < 4; i++) {
        float Ax = 0.0f;
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        if (_is_dof[idx]) {
            mul[i] = PV(idx);
            _p_out[idx] = mul[i];
            Ax += _a_diag[idx] * mul[i];
            int3 nb_tile_ijk = tile_ijk;
            int3 nb_voxel_ijk = { voxel_ijk.x + 1, voxel_ijk.y, voxel_ijk.z };
            if (nb_voxel_ijk.x == 8) {
                nb_tile_ijk.x++;
                nb_voxel_ijk.x = 0;
            }
            if (nb_tile_ijk.x < _tile_dim.x) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_x[idx] * PV(nb_idx);
            }
            nb_tile_ijk = tile_ijk;
            nb_voxel_ijk = { voxel_ijk.x, voxel_ijk.y + 1, voxel_ijk.z };
            if (nb_voxel_ijk.y == 8) {
                nb_tile_ijk.y++;
                nb_voxel_ijk.y = 0;
            }
            if (nb_tile_ijk.y < _tile_dim.y) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_y[idx] * PV(nb_idx);
            }
            nb_tile_ijk = tile_ijk;
            nb_voxel_ijk = { voxel_ijk.x, voxel_ijk.y, voxel_ijk.z + 1 };
            if (nb_voxel_ijk.z == 8) {
                nb_tile_ijk.z++;
                nb_voxel_ijk.z = 0;
            }
            if (nb_tile_ijk.z < _tile_dim.z) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_z[idx] * PV(nb_idx);
            }
            nb_tile_ijk = tile_ijk;
            nb_voxel_ijk = { voxel_ijk.x - 1, voxel_ijk.y, voxel_ijk.z };
            if (nb_voxel_ijk.x == -1) {
                nb_tile_ijk.x--;
                nb_voxel_ijk.x = 7;
            }
            if (nb_tile_ijk.x >= 0) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_x[nb_idx] * PV(nb_idx);
            }
            nb_tile_ijk = tile_ijk;
            nb_voxel_ijk = { voxel_ijk.x, voxel_ijk.y - 1, voxel_ijk.z };
            if (nb_voxel_ijk.y == -1) {
                nb_tile_ijk.y--;
                nb_voxel_ijk.y = 7;
            }
            if (nb_tile_ijk.y >= 0) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_y[nb_idx] * PV(nb_idx);
            }
            nb_tile_ijk = tile_ijk;
            nb_voxel_ijk = { voxel_ijk.x, voxel_ijk.y, voxel_ijk.z - 1 };
            if (nb_voxel_ijk.z == -1) {
                nb_tile_ijk.z--;
                nb_voxel_ijk.z = 7;
            }
            if (nb_tile_ijk.z >= 0) {
                int nb_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk) * 512 + VoxelIjkToIdx(nb_voxel_ijk);
                if (_is_dof[nb_idx])
                    Ax += _a_z[nb_idx] * PV(nb_idx);
            }
            mul[i] *= Ax;
        } else
            mul[i] = 0.0f;
        _result[idx] = Ax;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(mul);
    if (t_id == 0)
        _dot_buffer[tile_idx] = sum;
}

void Poisson::LaplacianDotAsync(std::shared_ptr<CuMemory<float>> _output, std::shared_ptr<CuMemory<float>> _dot_buffer, const std::shared_ptr<CuMemory<float>> _p_old, const std::shared_ptr<CuMemory<float>> _z, const std::shared_ptr<CuMemory<float>> _beta, bool _first, std::shared_ptr<CuMemory<float>> _p_out, cudaStream_t _stream) const
{
    int tile_num = Prod(tile_dim_);
    LaplacianDotKernel<<<tile_num, 128, 0, _stream>>>(_output->dev_ptr_, tile_dim_,
        _dot_buffer->dev_ptr_, _p_old->dev_ptr_, _z->dev_ptr_, _beta->dev_ptr_, _first ? 1 : 0,
        _p_out->dev_ptr_, tile_non_empty_->dev_ptr_, is_dof_->dev_ptr_, a_diag_->dev_ptr_,
        a_x_->dev_ptr_, a_y_->dev_ptr_, a_z_->dev_ptr_);
}

__global__ void GaussSeidelRestrictKernel(float* _x, int3 _tile_dim, float* _coarse_b, const char* _tile_non_empty, const char* _is_dof, const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z, const float* _b)
{
    __shared__ float shared_x[10][10][10];
    __shared__ float shared_b[8][8][8];
    __shared__ char shared_is_dof[10][10][10];
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);
    int t_id = threadIdx.x;

    char tile_non_empty = _tile_non_empty[tile_idx];
    if (tile_non_empty == 0)
        return;

    int phase = 0;
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = _b[idx];
        shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _is_dof[idx];
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] && (voxel_ijk.x + voxel_ijk.y + voxel_ijk.z) % 2 == phase)
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] / _a_diag[idx];
        else
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
    }
    int warp_id = t_id / 32;
    int lane_id = t_id % 32;
    if (warp_id < 2) {
        int u = t_id / 8;
        int v = t_id % 8;
        int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
        if (nb_tile_ijk.x >= 0) {
            int3 nb_voxel_ijk = { 7, u, v };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][u + 1][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][u + 1][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[0][u + 1][v + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[0][u + 1][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { u, 7, v };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[u + 1][0][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][0][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[u + 1][0][v + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[u + 1][0][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { u, v, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[u + 1][v + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][v + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[u + 1][v + 1][0] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[u + 1][v + 1][0] = 0;
    } else {
        int group_id = t_id - 64;
        int u = group_id / 8;
        int v = group_id % 8;
        int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x) {
            int3 nb_voxel_ijk = { 0, u, v };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][u + 1][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][u + 1][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[9][u + 1][v + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[9][u + 1][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { u, 0, v };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[u + 1][9][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][9][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[u + 1][9][v + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[u + 1][9][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { u, v, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[u + 1][v + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][v + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[u + 1][v + 1][9] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[u + 1][v + 1][9] = 0;
    }
    if (warp_id == 0 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { 7, 7, lane_id };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][0][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][0][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[0][0][lane_id + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[0][0][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { 7, 0, lane_id };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][9][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][9][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[0][9][lane_id + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[0][9][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { 7, lane_id, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][lane_id + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[0][lane_id + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[0][lane_id + 1][0] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[0][lane_id + 1][0] = 0;
    }
    if (warp_id == 1 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z + 1 };
        if (nb_tile_ijk.y >= 0 && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { lane_id, 7, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[lane_id + 1][0][9] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][0][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[lane_id + 1][0][9] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[lane_id + 1][0][9] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z + 1 };
        if (nb_tile_ijk.y < _tile_dim.y && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { lane_id, 0, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[lane_id + 1][9][9] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][9][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[lane_id + 1][9][9] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[lane_id + 1][9][9] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { 7, lane_id, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][lane_id + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[0][lane_id + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[0][lane_id + 1][9] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[0][lane_id + 1][9] = 0;
    }
    if (warp_id == 2 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { 0, 7, lane_id };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][0][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][0][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[9][0][lane_id + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[9][0][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { 0, 0, lane_id };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][9][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][9][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[9][9][lane_id + 1] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[9][9][lane_id + 1] = 0;

        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { 0, lane_id, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][lane_id + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[9][lane_id + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[9][lane_id + 1][9] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[9][lane_id + 1][9] = 0;
    }
    if (warp_id == 3 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z - 1 };
        if (nb_tile_ijk.y >= 0 && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { lane_id, 7, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[lane_id + 1][0][0] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][0][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[lane_id + 1][0][0] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[lane_id + 1][0][0] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z - 1 };
        if (nb_tile_ijk.y < _tile_dim.y && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { lane_id, 0, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[lane_id + 1][9][0] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][9][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[lane_id + 1][9][0] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[lane_id + 1][9][0] = 0;
        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { 0, lane_id, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][lane_id + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[9][lane_id + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == phase)
                shared_x[9][lane_id + 1][0] = _b[nb_idx] / _a_diag[nb_idx];
        } else
            shared_is_dof[9][lane_id + 1][0] = 0;
    }
    __syncthreads();
    phase = 1;
    for (int i = 0; i < 2; i++) {
        int id = i * 128 + t_id;
        int a = id / 32;
        int b = id % 32;
        int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
            float val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            int3 ijk = { tile_ijk.x * 8 + voxel_ijk.x, tile_ijk.y * 8 + voxel_ijk.y, tile_ijk.z * 8 + voxel_ijk.z };
            int idx = IjkToIdx(_tile_dim, ijk);
            if (shared_is_dof[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { ijk.x - 1, ijk.y, ijk.z })] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[idx] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { ijk.x, ijk.y - 1, ijk.z })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1])
                val -= _a_y[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { ijk.x, ijk.y, ijk.z - 1 })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2])
                val -= _a_z[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = val / _a_diag[idx];
        }
    }
    if (warp_id == 0) {
        int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
        if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (_is_dof[nb_idx - 64])
                val -= _a_x[nb_idx - 64] * (_b[nb_idx - 64] / _a_diag[nb_idx - 64]);
            if (shared_is_dof[1][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[1][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1];
            if (shared_is_dof[0][nb_voxel_ijk.y][nb_voxel_ijk.z + 1]) {
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[0][nb_voxel_ijk.y][nb_voxel_ijk.z + 1];
            }
            if (shared_is_dof[0][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[0][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1];
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z];
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2];
            shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
        if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[8][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[8][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx + 64])
                val -= _a_x[nb_idx] * (_b[nb_idx + 64] / _a_diag[nb_idx + 64]);
            if (shared_is_dof[9][nb_voxel_ijk.y][nb_voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[9][nb_voxel_ijk.y][nb_voxel_ijk.z + 1];
            if (shared_is_dof[9][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[9][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1];
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z];
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2];
            shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
    }
    if (warp_id == 1) {
        int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][0][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][0][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 2][0][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][0][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx - 8])
                val -= _a_y[nb_idx - 8] * (_b[nb_idx - 8] / _a_diag[nb_idx - 8]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][1][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][1][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z];
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 2];
            shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
        if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][9][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][9][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 2][9][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][9][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 1][8][nb_voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][8][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx + 8])
                val -= _a_y[nb_idx] * (_b[nb_idx + 8] / _a_diag[nb_idx + 8]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z];
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 2];
            shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
    }
    if (warp_id == 2) {
        int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 7 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][0])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][0];
            if (shared_is_dof[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][0])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][0];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][0])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][0];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][0])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][0];
            if (_is_dof[nb_idx - 1])
                val -= _a_z[nb_idx - 1] * (_b[nb_idx - 1] / _a_diag[nb_idx - 1]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][1])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][1];
            shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 0 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][9])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][9];
            if (shared_is_dof[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][9])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][9])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][9])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][8])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][8];
            if (_is_dof[nb_idx + 1])
                val -= _a_z[nb_idx] * (_b[nb_idx + 1] / _a_diag[nb_idx + 1]);
            shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = val / _a_diag[nb_idx];
        }
    }
    __syncthreads();
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        _x[idx] = shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1];
    }
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
            int3 ijk = { tile_ijk.x * 8 + voxel_ijk.x, tile_ijk.y * 8 + voxel_ijk.y, tile_ijk.z * 8 + voxel_ijk.z };
            int idx = IjkToIdx(_tile_dim, ijk);
            float val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] - _a_diag[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { ijk.x - 1, ijk.y, ijk.z })] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[idx] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { ijk.x, ijk.y - 1, ijk.z })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1])
                val -= _a_y[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { ijk.x, ijk.y, ijk.z - 1 })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2])
                val -= _a_z[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
            shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = val;
        } else
            shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = 0.0f;
    }
    __syncthreads();
    if (t_id < 64) {
        int3 rel_voxel_ijk = { t_id / 16, (t_id / 4) % 4, t_id % 4 };
        float val = 0.0f;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++) {
                    int3 fine_voxel_ijk = { rel_voxel_ijk.x * 2 + a, rel_voxel_ijk.y * 2 + b, rel_voxel_ijk.z * 2 + c };
                    val += shared_b[fine_voxel_ijk.x][fine_voxel_ijk.y][fine_voxel_ijk.z];
                }
        int3 coarse_tile_ijk = { tile_ijk.x / 2, tile_ijk.y / 2, tile_ijk.z / 2 };
        int3 coarse_voxel_offset = { 4 * (tile_ijk.x % 2), 4 * (tile_ijk.y % 2), 4 * (tile_ijk.z % 2) };
        int3 coarse_voxel_ijk = { coarse_voxel_offset.x + rel_voxel_ijk.x, coarse_voxel_offset.y + rel_voxel_ijk.y, coarse_voxel_offset.z + rel_voxel_ijk.z };
        int3 coarse_ijk = { coarse_tile_ijk.x * 8 + coarse_voxel_ijk.x, coarse_tile_ijk.y * 8 + coarse_voxel_ijk.y, coarse_tile_ijk.z * 8 + coarse_voxel_ijk.z };
        int3 coarse_tile_dim = { _tile_dim.x / 2, _tile_dim.y / 2, _tile_dim.z / 2 };
        int coarse_idx = IjkToIdx(coarse_tile_dim, coarse_ijk);
        _coarse_b[coarse_idx] = val * 0.125f;
    }
}
void Poisson::GaussSeidelRestrictAsync(std::shared_ptr<CuMemory<float>> _coarse_b, cudaStream_t _stream)
{
    float* x = x_->dev_ptr_;
    int tile_num = Prod(tile_dim_);
    float* coarse_b = _coarse_b->dev_ptr_;
    const float* b = b_->dev_ptr_;

    const char* is_dof = is_dof_->dev_ptr_;
    const float* a_diag = a_diag_->dev_ptr_;
    const float* a_x = a_x_->dev_ptr_;
    const float* a_y = a_y_->dev_ptr_;
    const float* a_z = a_z_->dev_ptr_;

    const char* tile_non_empty = tile_non_empty_->dev_ptr_;
    GaussSeidelRestrictKernel<<<tile_num, 128, 0, _stream>>>(x, tile_dim_, coarse_b, tile_non_empty, is_dof, a_diag, a_x, a_y, a_z, b);
}

__global__ void ProlongGaussSeidelDotKernel(float* _dst_x, int3 _tile_dim, const float* _x, const float* _coarse_x, const char* _tile_non_empty, const char* _is_dof, const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z, const float* _b, float* _dot_buffer, bool _do_dot)
{
    __shared__ float shared_x[10][10][10];
    __shared__ float shared_b[8][8][8];
    __shared__ char shared_is_dof[10][10][10];
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);
    int t_id = threadIdx.x;

    char tile_non_empty = _tile_non_empty[tile_idx];
    if (tile_non_empty == 0)
        return;

    int3 coarse_tile_dim = { _tile_dim.x / 2, _tile_dim.y / 2, _tile_dim.z / 2 };
    int3 coarse_tile_ijk = { tile_ijk.x / 2, tile_ijk.y / 2, tile_ijk.z / 2 };
    int coarse_tile_idx = TileIjkToIdx(coarse_tile_dim, coarse_tile_ijk);
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = _b[idx];
        shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _is_dof[idx];
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] && (voxel_ijk.x + voxel_ijk.y + voxel_ijk.z) % 2 == 0) {
            int3 coarse_voxel_ijk = { (tile_ijk.x % 2) * 4 + voxel_ijk.x / 2, (tile_ijk.y % 2) * 4 + voxel_ijk.y / 2, (tile_ijk.z % 2) * 4 + voxel_ijk.z / 2 };
            int coarse_voxel_idx = VoxelIjkToIdx(coarse_voxel_ijk);
            int coarse_idx = coarse_tile_idx * 512 + coarse_voxel_idx;
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _x[idx] + 2.0f * _coarse_x[coarse_idx];
        } else
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
    }
    int warp_id = t_id / 32;
    int lane_id = t_id % 32;
    if (warp_id < 2) {
        int u = t_id / 8;
        int v = t_id % 8;
        int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
        if (nb_tile_ijk.x >= 0) {
            int3 nb_voxel_ijk = { 7, u, v };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[0][u + 1][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][u + 1][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[0][u + 1][v + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[0][u + 1][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { u, 7, v };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[u + 1][0][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][0][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[u + 1][0][v + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[u + 1][0][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { u, v, 7 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[u + 1][v + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][v + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[u + 1][v + 1][0] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[u + 1][v + 1][0] = 0;
    } else {
        int group_id = t_id - 64;
        int u = group_id / 8;
        int v = group_id % 8;
        int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x) {
            int3 nb_voxel_ijk = { 0, u, v };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[9][u + 1][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][u + 1][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[9][u + 1][v + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[9][u + 1][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { u, 0, v };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[u + 1][9][v + 1] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][9][v + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[u + 1][9][v + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[u + 1][9][v + 1] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { u, v, 0 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[u + 1][v + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[u + 1][v + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[u + 1][v + 1][9] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[u + 1][v + 1][9] = 0;
    }
    if (warp_id == 0 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { 7, 7, lane_id };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[0][0][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][0][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[0][0][lane_id + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[0][0][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { 7, 0, lane_id };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[0][9][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[0][9][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[0][9][lane_id + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[0][9][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { 7, lane_id, 7 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[0][lane_id + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[0][lane_id + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[0][lane_id + 1][0] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[0][lane_id + 1][0] = 0;
    }
    if (warp_id == 1 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z + 1 };
        if (nb_tile_ijk.y >= 0 && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { lane_id, 7, 0 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[lane_id + 1][0][9] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][0][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[lane_id + 1][0][9] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[lane_id + 1][0][9] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z + 1 };
        if (nb_tile_ijk.y < _tile_dim.y && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { lane_id, 0, 0 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[lane_id + 1][9][9] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][9][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[lane_id + 1][9][9] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[lane_id + 1][9][9] = 0;
        nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.x >= 0 && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { 7, lane_id, 0 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[0][lane_id + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[0][lane_id + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[0][lane_id + 1][9] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[0][lane_id + 1][9] = 0;
    }
    if (warp_id == 2 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y - 1, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.y >= 0) {
            int3 nb_voxel_ijk = { 0, 7, lane_id };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[9][0][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][0][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[9][0][lane_id + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[9][0][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y + 1, tile_ijk.z };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.y < _tile_dim.y) {
            int3 nb_voxel_ijk = { 0, 0, lane_id };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[9][9][lane_id + 1] = _is_dof[nb_idx];
            if (shared_is_dof[9][9][lane_id + 1] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[9][9][lane_id + 1] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[9][9][lane_id + 1] = 0;
        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z + 1 };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.z < _tile_dim.z) {
            int3 nb_voxel_ijk = { 0, lane_id, 0 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[9][lane_id + 1][9] = _is_dof[nb_idx];
            if (shared_is_dof[9][lane_id + 1][9] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[9][lane_id + 1][9] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[9][lane_id + 1][9] = 0;
    }
    if (warp_id == 3 && lane_id < 8) {
        int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z - 1 };
        if (nb_tile_ijk.y >= 0 && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { lane_id, 7, 7 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[lane_id + 1][0][0] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][0][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[lane_id + 1][0][0] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[lane_id + 1][0][0] = 0;
        nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z - 1 };
        if (nb_tile_ijk.y < _tile_dim.y && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { lane_id, 0, 7 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[lane_id + 1][9][0] = _is_dof[nb_idx];
            if (shared_is_dof[lane_id + 1][9][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[lane_id + 1][9][0] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[lane_id + 1][9][0] = 0;
        nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z - 1 };
        if (nb_tile_ijk.x < _tile_dim.x && nb_tile_ijk.z >= 0) {
            int3 nb_voxel_ijk = { 0, lane_id, 7 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            shared_is_dof[9][lane_id + 1][0] = _is_dof[nb_idx];
            if (shared_is_dof[9][lane_id + 1][0] && (nb_voxel_ijk.x + nb_voxel_ijk.y + nb_voxel_ijk.z) % 2 == 0) {
                int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
                int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
                shared_x[9][lane_id + 1][0] = _x[nb_idx] + 2.0f * _coarse_x[coarse_nb_idx];
            }
        } else
            shared_is_dof[9][lane_id + 1][0] = 0;
    }
    __syncthreads();
    for (int i = 0; i < 2; i++) {
        int id = i * 128 + t_id;
        int a = id / 32;
        int b = id % 32;
        int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
            float val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            int3 ijk = { tile_ijk.x * 8 + voxel_ijk.x, tile_ijk.y * 8 + voxel_ijk.y, tile_ijk.z * 8 + voxel_ijk.z };
            int idx = IjkToIdx(_tile_dim, ijk);
            if (shared_is_dof[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { ijk.x - 1, ijk.y, ijk.z })] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[idx] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { ijk.x, ijk.y - 1, ijk.z })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1])
                val -= _a_y[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { ijk.x, ijk.y, ijk.z - 1 })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2])
                val -= _a_z[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = val / _a_diag[idx];
        }
    }
    if (warp_id == 0) {
        int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
        if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (_is_dof[nb_idx - 64])
                val -= _a_x[nb_idx - 64] * (_x[nb_idx - 64] + 2.0f * _coarse_x[coarse_nb_idx]);
            if (shared_is_dof[1][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[1][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1];
            if (shared_is_dof[0][nb_voxel_ijk.y][nb_voxel_ijk.z + 1]) {
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[0][nb_voxel_ijk.y][nb_voxel_ijk.z + 1];
            }
            if (shared_is_dof[0][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[0][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1];
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z];
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2];
            shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
        if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[8][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[8][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx + 64])
                val -= _a_x[nb_idx] * (_x[nb_idx + 64] + 2.0f * _coarse_x[coarse_nb_idx]);
            if (shared_is_dof[9][nb_voxel_ijk.y][nb_voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[9][nb_voxel_ijk.y][nb_voxel_ijk.z + 1];
            if (shared_is_dof[9][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[9][nb_voxel_ijk.y + 2][nb_voxel_ijk.z + 1];
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z];
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 2];
            shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
    }
    if (warp_id == 1) {
        int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][0][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][0][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 2][0][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][0][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx - 8])
                val -= _a_y[nb_idx - 8] * (_x[nb_idx - 8] + 2.0f * _coarse_x[coarse_nb_idx]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][1][nb_voxel_ijk.z + 1])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][1][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z];
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 2];
            shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
        if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][9][nb_voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][9][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 2][9][nb_voxel_ijk.z + 1])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][9][nb_voxel_ijk.z + 1];
            if (shared_is_dof[nb_voxel_ijk.x + 1][8][nb_voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][8][nb_voxel_ijk.z + 1];
            if (_is_dof[nb_idx + 8])
                val -= _a_y[nb_idx] * (_x[nb_idx + 8] + 2.0f * _coarse_x[coarse_nb_idx]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z];
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 2])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 2];
            shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = val / _a_diag[nb_idx];
        }
    }
    if (warp_id == 2) {
        int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 7 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][0])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][0];
            if (shared_is_dof[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][0])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][0];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][0])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][0];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][0])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][0];
            if (_is_dof[nb_idx - 1])
                val -= _a_z[nb_idx - 1] * (_x[nb_idx - 1] + 2.0f * _coarse_x[coarse_nb_idx]);
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][1])
                val -= _a_z[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][1];
            shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = val / _a_diag[nb_idx];
        }
        nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 0 };
        if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
            int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
            int3 coarse_nb_ijk = { nb_ijk.x / 2, nb_ijk.y / 2, nb_ijk.z / 2 };
            int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
            int coarse_nb_idx = IjkToIdx(coarse_tile_dim, coarse_nb_ijk);
            float val = _b[nb_idx];
            if (shared_is_dof[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][9])
                val -= _a_x[IjkToIdx(_tile_dim, { nb_ijk.x - 1, nb_ijk.y, nb_ijk.z })] * shared_x[nb_voxel_ijk.x][nb_voxel_ijk.y + 1][9];
            if (shared_is_dof[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][9])
                val -= _a_x[nb_idx] * shared_x[nb_voxel_ijk.x + 2][nb_voxel_ijk.y + 1][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][9])
                val -= _a_y[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y - 1, nb_ijk.z })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][9])
                val -= _a_y[nb_idx] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 2][9];
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][8])
                val -= _a_z[IjkToIdx(_tile_dim, { nb_ijk.x, nb_ijk.y, nb_ijk.z - 1 })] * shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][8];
            if (_is_dof[nb_idx + 1])
                val -= _a_z[nb_idx] * (_x[nb_idx + 1] + 2.0f * _coarse_x[coarse_nb_idx]);
            shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = val / _a_diag[nb_idx];
        }
    }
    __syncthreads();
    for (int i = 0; i < 2; i++) {
        int id = i * 128 + t_id;
        int a = id / 32;
        int b = id % 32;
        int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + (b / 4 + a) % 2 };
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
            float val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            int3 ijk = { tile_ijk.x * 8 + voxel_ijk.x, tile_ijk.y * 8 + voxel_ijk.y, tile_ijk.z * 8 + voxel_ijk.z };
            int idx = IjkToIdx(_tile_dim, ijk);
            if (shared_is_dof[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[IjkToIdx(_tile_dim, { ijk.x - 1, ijk.y, ijk.z })] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1])
                val -= _a_x[idx] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1])
                val -= _a_y[IjkToIdx(_tile_dim, { ijk.x, ijk.y - 1, ijk.z })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1])
                val -= _a_y[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z])
                val -= _a_z[IjkToIdx(_tile_dim, { ijk.x, ijk.y, ijk.z - 1 })] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2])
                val -= _a_z[idx] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
            shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = val / _a_diag[idx];
        }
    }
    __syncthreads();
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        _dst_x[idx] = shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1];
    }
    if (_do_dot) {
        float mul[4];
        for (int i = 0; i < 4; i++) {
            int voxel_idx = i * 128 + t_id;
            int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
            mul[i] = shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] * shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
        }
        using BlockReduce = cub::BlockReduce<float, 128>;
        __shared__ typename BlockReduce::TempStorage temp_storage;
        float sum = BlockReduce(temp_storage).Sum(mul);
        if (t_id == 0)
            _dot_buffer[tile_idx] = sum;
    }
}
void Poisson::ProlongGaussSeidelDotAsync(const std::shared_ptr<CuMemory<float>> _coarse_x, std::shared_ptr<CuMemory<float>> _dot_buffer, bool _do_dot, cudaStream_t _stream)
{
    int tile_num = Prod(tile_dim_);
    float* dst_x = buffer_->dev_ptr_;
    const float* x = x_->dev_ptr_;
    const float* b = b_->dev_ptr_;
    const float* coarse_x = _coarse_x->dev_ptr_;
    const char* is_dof = is_dof_->dev_ptr_;
    const float* a_diag = a_diag_->dev_ptr_;
    const float* a_x = a_x_->dev_ptr_;
    const float* a_y = a_y_->dev_ptr_;
    const float* a_z = a_z_->dev_ptr_;
    const char* tile_non_empty = tile_non_empty_->dev_ptr_;
    float* dot_buffer = _dot_buffer->dev_ptr_;
    ProlongGaussSeidelDotKernel<<<tile_num, 128, 0, _stream>>>(dst_x, tile_dim_, x, coarse_x, tile_non_empty, is_dof, a_diag, a_x, a_y, a_z, b, dot_buffer, _do_dot);
    x_.swap(buffer_);
}

__global__ void CoarsestGaussSeidelKernel(float* _x, int3 _tile_dim, const char* _is_dof, const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z, const float* _b, int _iter_num)
{
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);
    int t_id = threadIdx.x;
    __shared__ float shared_x[10][10][10];
    __shared__ char shared_is_dof[10][10][10];
    __shared__ float shared_inv_a_diag[8][8][8];
    __shared__ float shared_a_x[9][8][8];
    __shared__ float shared_a_y[8][9][8];
    __shared__ float shared_a_z[8][8][9];
    __shared__ float shared_b[8][8][8];
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 voxel_ijk = VoxelIdxToIjk(voxel_idx);
        int idx = tile_idx * 512 + voxel_idx;
        shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _is_dof[idx];
        if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1])
            shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = 1.0f / _a_diag[idx];
        else
            shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = 0.0f;
        shared_a_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z] = _a_x[idx];
        shared_a_y[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z] = _a_y[idx];
        shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z + 1] = _a_z[idx];
        shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] = _b[idx];
        _x[idx] = 0.0f;
    }
    int warp_id = t_id / 32;
    int lane_id = t_id % 32;
    if (warp_id < 2) {
        int a = t_id / 8;
        int b = t_id % 8;
        if (tile_ijk.x > 0) {
            int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
            int3 nb_voxel_ijk = { 7, a, b };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[0][a + 1][b + 1] = _is_dof[nb_idx];
            shared_a_x[0][a][b] = _a_x[nb_idx];
        } else
            shared_is_dof[0][a + 1][b + 1] = 0;
        if (tile_ijk.y > 0) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
            int3 nb_voxel_ijk = { a, 7, b };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[a + 1][0][b + 1] = _is_dof[nb_idx];
            shared_a_y[a][0][b] = _a_y[nb_idx];
        } else
            shared_is_dof[a + 1][0][b + 1] = 0;
        if (tile_ijk.z > 0) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
            int3 nb_voxel_ijk = { a, b, 7 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[a + 1][b + 1][0] = _is_dof[nb_idx];
            shared_a_z[a][b][0] = _a_z[nb_idx];
        } else
            shared_is_dof[a + 1][b + 1][0] = 0;
    } else {
        int group_id = t_id - 64;
        int a = group_id / 8;
        int b = group_id % 8;
        if (tile_ijk.x < _tile_dim.x - 1) {
            int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
            int3 nb_voxel_ijk = { 0, a, b };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[9][a + 1][b + 1] = _is_dof[nb_idx];
        } else
            shared_is_dof[9][a + 1][b + 1] = 0;
        if (tile_ijk.y < _tile_dim.y - 1) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
            int3 nb_voxel_ijk = { a, 0, b };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[a + 1][9][b + 1] = _is_dof[nb_idx];
        } else
            shared_is_dof[a + 1][9][b + 1] = 0;
        if (tile_ijk.z < _tile_dim.z - 1) {
            int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
            int3 nb_voxel_ijk = { a, b, 0 };
            int nb_tile_idx = TileIjkToIdx(_tile_dim, nb_tile_ijk);
            int nb_voxel_idx = VoxelIjkToIdx(nb_voxel_ijk);
            int nb_idx = nb_tile_idx * 512 + nb_voxel_idx;
            shared_is_dof[a + 1][b + 1][9] = _is_dof[nb_idx];
        } else
            shared_is_dof[a + 1][b + 1][9] = 0;
    }
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    grid.sync();

    int half_iter_num = _iter_num / 2;
    for (int iter = 0; iter < half_iter_num; iter++) {
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1])
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _x[idx];
            else
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 0) {
            int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 1) {
            int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 2) {
            int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 7 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 0 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + (b / 4 + a) % 2 };
            float val = 0.0f;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
                val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
                val -= shared_a_x[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z + 1] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
                val *= shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            }
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            _x[idx] = val;
        }
        grid.sync();

        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + (b / 4 + a) % 2 };
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1])
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _x[idx];
            else
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 0) {
            int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 1) {
            int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 2) {
            int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 7 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 0 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
            float val = 0.0f;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
                val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
                val -= shared_a_x[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z + 1] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];

                val *= shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            }
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            _x[idx] = val;
        }
        grid.sync();
    }

    for (int iter = 0; iter < half_iter_num; iter++) {
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + (b / 4 + a) % 2 };
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1])
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _x[idx];
            else
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 0) {
            int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 1) {
            int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 2) {
            int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 7 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 0 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
            float val = 0.0f;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
                val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
                val -= shared_a_x[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z + 1] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];

                val *= shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            }
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            _x[idx] = val;
        }
        grid.sync();
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + !((b / 4 + a) % 2) };
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1])
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = _x[idx];
            else
                shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 0) {
            int3 nb_voxel_ijk = { 7, lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x - 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[0][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { 0, lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x + 1, tile_ijk.y, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = _x[nb_idx];

            } else
                shared_x[9][nb_voxel_ijk.y + 1][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 1) {
            int3 nb_voxel_ijk = { lane_id / 4, 7, 2 * (lane_id % 4) + (lane_id / 4) % 2 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y - 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][0][nb_voxel_ijk.z + 1] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 0, 2 * (lane_id % 4) + !((lane_id / 4) % 2) };
            if (shared_is_dof[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y + 1, tile_ijk.z };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][9][nb_voxel_ijk.z + 1] = 0.0f;
        }
        if (warp_id == 2) {
            int3 nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + (lane_id / 4) % 2, 7 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z - 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][0] = 0.0f;
            nb_voxel_ijk = { lane_id / 4, 2 * (lane_id % 4) + !((lane_id / 4) % 2), 0 };
            if (shared_is_dof[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9]) {
                int3 nb_tile_ijk = { tile_ijk.x, tile_ijk.y, tile_ijk.z + 1 };
                int3 nb_ijk = { nb_tile_ijk.x * 8 + nb_voxel_ijk.x, nb_tile_ijk.y * 8 + nb_voxel_ijk.y, nb_tile_ijk.z * 8 + nb_voxel_ijk.z };
                int nb_idx = IjkToIdx(_tile_dim, nb_ijk);
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = _x[nb_idx];
            } else
                shared_x[nb_voxel_ijk.x + 1][nb_voxel_ijk.y + 1][9] = 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < 2; i++) {
            int id = i * 128 + t_id;
            int a = id / 32;
            int b = id % 32;
            int3 voxel_ijk = { a, b / 4, 2 * (b % 4) + (b / 4 + a) % 2 };
            float val = 0.0f;
            if (shared_is_dof[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 1]) {
                val = shared_b[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
                val -= shared_a_x[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 2][voxel_ijk.y + 1][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y][voxel_ijk.z + 1];
                val -= shared_a_y[voxel_ijk.x][voxel_ijk.y + 1][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 2][voxel_ijk.z + 1];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z];
                val -= shared_a_z[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z + 1] * shared_x[voxel_ijk.x + 1][voxel_ijk.y + 1][voxel_ijk.z + 2];
                val *= shared_inv_a_diag[voxel_ijk.x][voxel_ijk.y][voxel_ijk.z];
            }
            int voxel_idx = VoxelIjkToIdx(voxel_ijk);
            int idx = tile_idx * 512 + voxel_idx;
            _x[idx] = val;
        }
        grid.sync();
    }
}

void Poisson::CoarsestGaussSeidelAsync(int _num_iter, cudaStream_t _stream)
{
    dim3 blocks_per_grid(Prod(tile_dim_));
    dim3 threads_per_block(128);
    float* x = x_->dev_ptr_;
    const char* is_dof = is_dof_->dev_ptr_;
    const float* a_diag = a_diag_->dev_ptr_;
    const float* a_x = a_x_->dev_ptr_;
    const float* a_y = a_y_->dev_ptr_;
    const float* a_z = a_z_->dev_ptr_;
    const float* b = b_->dev_ptr_;
    void* args[] = { (void*)&x, (void*)&tile_dim_, (void*)&is_dof, (void*)&a_diag, (void*)&a_x, (void*)&a_y, (void*)&a_z, (void*)&b, (void*)&_num_iter };
    ck(cudaLaunchCooperativeKernel((void*)CoarsestGaussSeidelKernel, blocks_per_grid,
           threads_per_block, args, 0, _stream), "cudaLaunchCooperativeKernel");
}

void AMGPCG::Alloc(int3 _tile_dim, int _level_num)
{
    tile_dim_ = _tile_dim;
    level_num_ = _level_num;

    rTr_ = std::make_shared<CuMemory<float>>(1);
    sum_ = std::make_shared<CuMemory<float>>(1);
    mean_ = std::make_shared<CuMemory<float>>(1);
    n_dof_ = std::make_shared<CuMemory<float>>(1);
    old_zTr_ = std::make_shared<CuMemory<float>>(1);
    new_zTr_ = std::make_shared<CuMemory<float>>(1);
    pAp_ = std::make_shared<CuMemory<float>>(1);
    alpha_ = std::make_shared<CuMemory<float>>(1);
    beta_ = std::make_shared<CuMemory<float>>(1);

    int voxel_num = Prod(tile_dim_) * 512;
    x_ = std::make_shared<CuMemory<float>>(voxel_num);
    p_ = std::make_shared<CuMemory<float>>(voxel_num);
    p2_ = std::make_shared<CuMemory<float>>(voxel_num);
    Ap_ = std::make_shared<CuMemory<float>>(voxel_num);

    int tile_num = Prod(tile_dim_);
    size_t tmp_size;
    dot_buffer_ = std::make_shared<CuMemory<float>>(Prod(tile_dim_));
    cub::DeviceReduce::Sum(nullptr, tmp_size, dot_buffer_->dev_ptr_, alpha_->dev_ptr_, tile_num);
    int tmp_size_int = tmp_size;
    dot_tmp_ = std::make_shared<CuMemory<char>>(tmp_size_int);

    poisson_vector_.resize(level_num_);
    int3 l_tile_dim = tile_dim_;
    for (int l = 0; l < level_num_; l++) {
        poisson_vector_[l].Alloc(l_tile_dim);
        l_tile_dim = { (l_tile_dim.x + 1) / 2, (l_tile_dim.y + 1) / 2, (l_tile_dim.z + 1) / 2 };
    }
    ck(cudaMallocHost(&h_scalar_, sizeof(float)), "cudaMallocHost");
}

AMGPCG::AMGPCG(int3 _tile_dim, int _level_num)
{
    Alloc(_tile_dim, _level_num);
}

__global__ void CoarsenKernel(char* _coarse_is_dof, float* _coarse_a_diag, float* _coarse_a_x, float* _coarse_a_y, float* _coarse_a_z, int3 _coarse_tile_dim, int3 _fine_tile_dim,
    const char* _fine_is_dof, const float* _fine_a_diag, const float* _fine_a_x, const float* _fine_a_y, const float* _fine_a_z)
{
    int3 fine_tile_dim = { _coarse_tile_dim.x * 2, _coarse_tile_dim.y * 2, _coarse_tile_dim.z * 2 };
    char fine_is_dof[2][2][2];
    int coarse_tile_idx = blockIdx.x;
    int3 coarse_tile_ijk = TileIdxToIjk(_coarse_tile_dim, coarse_tile_idx);
    int t_id = threadIdx.x;
    for (int i = 0; i < 4; i++) {
        int coarse_voxel_idx = i * 128 + t_id;
        int3 coarse_voxel_ijk = VoxelIdxToIjk(coarse_voxel_idx);
        int3 fine_tile_ijk = { coarse_tile_ijk.x * 2, coarse_tile_ijk.y * 2, coarse_tile_ijk.z * 2 };
        int3 fine_base_voxel_ijk = { coarse_voxel_ijk.x * 2, coarse_voxel_ijk.y * 2, coarse_voxel_ijk.z * 2 };
        if (fine_base_voxel_ijk.x >= 8) {
            fine_base_voxel_ijk.x -= 8;
            fine_tile_ijk.x++;
        }
        if (fine_base_voxel_ijk.y >= 8) {
            fine_base_voxel_ijk.y -= 8;
            fine_tile_ijk.y++;
        }
        if (fine_base_voxel_ijk.z >= 8) {
            fine_base_voxel_ijk.z -= 8;
            fine_tile_ijk.z++;
        }
        int fine_tile_idx = TileIjkToIdx(fine_tile_dim, fine_tile_ijk);

        char coarse_is_dof = (char)0;
        if (fine_tile_ijk.x < _fine_tile_dim.x && fine_tile_ijk.y < _fine_tile_dim.y && fine_tile_ijk.z < _fine_tile_dim.z) {
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++)
                    for (int c = 0; c < 2; c++) {
                        int3 fine_target_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + c };
                        int fine_target_voxel_idx = VoxelIjkToIdx(fine_target_voxel_ijk);
                        fine_is_dof[a][b][c] = _fine_is_dof[fine_tile_idx * 512 + fine_target_voxel_idx];
                        if (fine_is_dof[a][b][c])
                            coarse_is_dof = (char)1;
                    }
        }
        _coarse_is_dof[coarse_tile_idx * 512 + coarse_voxel_idx] = coarse_is_dof;

        float coarse_a_diag = 0.0f;
        if (coarse_is_dof)
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++)
                    for (int c = 0; c < 2; c++)
                        if (fine_is_dof[a][b][c]) {
                            int3 fine_target_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + c };
                            int fine_target_voxel_idx = VoxelIjkToIdx(fine_target_voxel_ijk);
                            coarse_a_diag += _fine_a_diag[fine_tile_idx * 512 + fine_target_voxel_idx];
                            if (a == 0 && fine_is_dof[1][b][c])
                                coarse_a_diag += 2.0f * _fine_a_x[fine_tile_idx * 512 + fine_target_voxel_idx];
                            if (b == 0 && fine_is_dof[a][1][c])
                                coarse_a_diag += 2.0f * _fine_a_y[fine_tile_idx * 512 + fine_target_voxel_idx];
                            if (c == 0 && fine_is_dof[a][b][1])
                                coarse_a_diag += 2.0f * _fine_a_z[fine_tile_idx * 512 + fine_target_voxel_idx];
                        }
        coarse_a_diag *= 0.125f;
        _coarse_a_diag[coarse_tile_idx * 512 + coarse_voxel_idx] = coarse_a_diag;

        float coarse_a_x = 0.0f;
        if (coarse_is_dof)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++)
                    if (fine_is_dof[1][b][c]) {
                        int3 fine_target_voxel_ijk = { fine_base_voxel_ijk.x + 1, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + c };
                        int fine_target_voxel_idx = VoxelIjkToIdx(fine_target_voxel_ijk);
                        int3 fine_nb_voxel_ijk = { fine_base_voxel_ijk.x + 2, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + c };
                        int3 fine_nb_tile_ijk = fine_tile_ijk;
                        if (fine_nb_voxel_ijk.x == 8) {
                            fine_nb_voxel_ijk.x = 0;
                            fine_nb_tile_ijk.x++;
                        }
                        if (fine_nb_tile_ijk.x < fine_tile_dim.x) {
                            int fine_nb_tile_idx = TileIjkToIdx(fine_tile_dim, fine_nb_tile_ijk);
                            int fine_nb_voxel_idx = VoxelIjkToIdx(fine_nb_voxel_ijk);
                            if (_fine_is_dof[fine_nb_tile_idx * 512 + fine_nb_voxel_idx])
                                coarse_a_x += _fine_a_x[fine_tile_idx * 512 + fine_target_voxel_idx];
                        }
                    }
        coarse_a_x *= 0.125f;
        _coarse_a_x[coarse_tile_idx * 512 + coarse_voxel_idx] = coarse_a_x;

        float coarse_a_y = 0.0f;
        if (coarse_is_dof)
            for (int a = 0; a < 2; a++)
                for (int c = 0; c < 2; c++)
                    if (fine_is_dof[a][1][c]) {
                        int3 fine_target_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + 1, fine_base_voxel_ijk.z + c };
                        int fine_target_voxel_idx = VoxelIjkToIdx(fine_target_voxel_ijk);
                        int3 fine_nb_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + 2, fine_base_voxel_ijk.z + c };
                        int3 fine_nb_tile_ijk = fine_tile_ijk;
                        if (fine_nb_voxel_ijk.y == 8) {
                            fine_nb_voxel_ijk.y = 0;
                            fine_nb_tile_ijk.y++;
                        }
                        if (fine_nb_tile_ijk.y < fine_tile_dim.y) {
                            int fine_nb_tile_idx = TileIjkToIdx(fine_tile_dim, fine_nb_tile_ijk);
                            int fine_nb_voxel_idx = VoxelIjkToIdx(fine_nb_voxel_ijk);
                            if (_fine_is_dof[fine_nb_tile_idx * 512 + fine_nb_voxel_idx])
                                coarse_a_y += _fine_a_y[fine_tile_idx * 512 + fine_target_voxel_idx];
                        }
                    }
        coarse_a_y *= 0.125f;
        _coarse_a_y[coarse_tile_idx * 512 + coarse_voxel_idx] = coarse_a_y;

        float coarse_a_z = 0.0f;
        if (coarse_is_dof)
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++)
                    if (fine_is_dof[a][b][1]) {
                        int3 fine_target_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + 1 };
                        int fine_target_voxel_idx = VoxelIjkToIdx(fine_target_voxel_ijk);
                        int3 fine_nb_voxel_ijk = { fine_base_voxel_ijk.x + a, fine_base_voxel_ijk.y + b, fine_base_voxel_ijk.z + 2 };
                        int3 fine_nb_tile_ijk = fine_tile_ijk;
                        if (fine_nb_voxel_ijk.z == 8) {
                            fine_nb_voxel_ijk.z = 0;
                            fine_nb_tile_ijk.z++;
                        }
                        if (fine_nb_tile_ijk.z < fine_tile_dim.z) {
                            int fine_nb_tile_idx = TileIjkToIdx(fine_tile_dim, fine_nb_tile_ijk);
                            int fine_nb_voxel_idx = VoxelIjkToIdx(fine_nb_voxel_ijk);
                            if (_fine_is_dof[fine_nb_tile_idx * 512 + fine_nb_voxel_idx])
                                coarse_a_z += _fine_a_z[fine_tile_idx * 512 + fine_target_voxel_idx];
                        }
                    }
        coarse_a_z *= 0.125f;
        _coarse_a_z[coarse_tile_idx * 512 + coarse_voxel_idx] = coarse_a_z;
    }
}

void AMGPCG::BuildAsync(cudaStream_t _stream)
{
    poisson_vector_[0].MarkNonEmptyAsync(_stream);
    for (int i = 1; i < level_num_; i++) {
        {
            char* coarse_is_dof = poisson_vector_[i].is_dof_->dev_ptr_;
            float* coarse_a_diag = poisson_vector_[i].a_diag_->dev_ptr_;
            float* coarse_a_x = poisson_vector_[i].a_x_->dev_ptr_;
            float* coarse_a_y = poisson_vector_[i].a_y_->dev_ptr_;
            float* coarse_a_z = poisson_vector_[i].a_z_->dev_ptr_;
            int3 coarse_tile_dim = poisson_vector_[i].tile_dim_;
            int3 fine_tile_dim = poisson_vector_[i - 1].tile_dim_;
            const char* fine_is_dof = poisson_vector_[i - 1].is_dof_->dev_ptr_;
            const float* fine_a_diag = poisson_vector_[i - 1].a_diag_->dev_ptr_;
            const float* fine_a_x = poisson_vector_[i - 1].a_x_->dev_ptr_;
            const float* fine_a_y = poisson_vector_[i - 1].a_y_->dev_ptr_;
            const float* fine_a_z = poisson_vector_[i - 1].a_z_->dev_ptr_;
            int coarse_tile_num = Prod(coarse_tile_dim);
            CoarsenKernel<<<coarse_tile_num, 128, 0, _stream>>>(coarse_is_dof, coarse_a_diag, coarse_a_x, coarse_a_y, coarse_a_z, coarse_tile_dim, fine_tile_dim, fine_is_dof, fine_a_diag, fine_a_x, fine_a_y, fine_a_z);
            poisson_vector_[i].MarkNonEmptyAsync(_stream);
        }
    }
}

void AMGPCG::CycleAsync(int _l, cudaStream_t _stream)
{
    if (_l == level_num_ - 1) {
        poisson_vector_[_l].CoarsestGaussSeidelAsync(kBottomSmoothing, _stream);
        return;
    }
    poisson_vector_[_l].GaussSeidelRestrictAsync(poisson_vector_[_l + 1].b_, _stream);
    CycleAsync(_l + 1, _stream);
    poisson_vector_[_l].ProlongGaussSeidelDotAsync(poisson_vector_[_l + 1].x_, dot_buffer_,
        _l == 0, _stream);

    if (_l >= 1 && _l <= kDeepestRepeatLevel)
        for (int g = 1; g < kCoarseCycles; g++) {
            poisson_vector_[_l].ResidualRestrictAsync(poisson_vector_[_l + 1].b_,
                poisson_vector_[_l + 1].tile_dim_, _stream);
            CycleAsync(_l + 1, _stream);
            poisson_vector_[_l].ProlongGaussSeidelDotAsync(poisson_vector_[_l + 1].x_,
                dot_buffer_, false, _stream);
        }
}

__global__ void DotTileKernel(float* _dot_buffer, int3 _tile_dim, const char* _is_dof,
    const float* _src1, const float* _src2);

// z = M^-1 r into level 0's x_, and each tile's part of z . r into dot_buffer_ (fused into
// the last level-0 sweep, except with a single level, where the coarsest smoother is all).
void AMGPCG::VcycleDotAsync(cudaStream_t _stream)
{
    CycleAsync(0, _stream);
    if (level_num_ == 1) {
        const Poisson& fine = poisson_vector_[0];
        DotTileKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(dot_buffer_->dev_ptr_, tile_dim_,
            fine.is_dof_->dev_ptr_, fine.x_->dev_ptr_, fine.b_->dev_ptr_);
    }
}

__device__ __forceinline__ float ResidualAt(int3 _tile_dim, int3 _dim, int3 _ijk, int _idx,
    const char* _is_dof, const float* _a_diag, const float* _a_x, const float* _a_y,
    const float* _a_z, const float* _b, const float* _x)
{
    float r = _b[_idx] - _a_diag[_idx] * _x[_idx];
    int nb;
    if (_ijk.x > 0)          { nb = IjkToIdx(_tile_dim, { _ijk.x - 1, _ijk.y, _ijk.z }); if (_is_dof[nb]) r -= _a_x[nb]   * _x[nb]; }
    if (_ijk.x < _dim.x - 1) { nb = IjkToIdx(_tile_dim, { _ijk.x + 1, _ijk.y, _ijk.z }); if (_is_dof[nb]) r -= _a_x[_idx] * _x[nb]; }
    if (_ijk.y > 0)          { nb = IjkToIdx(_tile_dim, { _ijk.x, _ijk.y - 1, _ijk.z }); if (_is_dof[nb]) r -= _a_y[nb]   * _x[nb]; }
    if (_ijk.y < _dim.y - 1) { nb = IjkToIdx(_tile_dim, { _ijk.x, _ijk.y + 1, _ijk.z }); if (_is_dof[nb]) r -= _a_y[_idx] * _x[nb]; }
    if (_ijk.z > 0)          { nb = IjkToIdx(_tile_dim, { _ijk.x, _ijk.y, _ijk.z - 1 }); if (_is_dof[nb]) r -= _a_z[nb]   * _x[nb]; }
    if (_ijk.z < _dim.z - 1) { nb = IjkToIdx(_tile_dim, { _ijk.x, _ijk.y, _ijk.z + 1 }); if (_is_dof[nb]) r -= _a_z[_idx] * _x[nb]; }
    return r;
}

#define VOXEL_SETUP                                                        \
    int tile_idx = blockIdx.x;                                             \
    int3 tile_ijk = TileIdxToIjk(_tile_dim, tile_idx);                     \
    int3 dim = { _tile_dim.x * 8, _tile_dim.y * 8, _tile_dim.z * 8 };      \
    int t_id = threadIdx.x;

__global__ void ResidualKernel(float* _r, const float* _x, int3 _tile_dim, const char* _is_dof,
    const float* _a_diag, const float* _a_x, const float* _a_y, const float* _a_z, const float* _b)
{
    VOXEL_SETUP
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int idx = tile_idx * 512 + voxel_idx;
        if (!_is_dof[idx]) { _r[idx] = 0.0f; continue; }
        int3 v = VoxelIdxToIjk(voxel_idx);
        int3 ijk = { tile_ijk.x * 8 + v.x, tile_ijk.y * 8 + v.y, tile_ijk.z * 8 + v.z };
        _r[idx] = ResidualAt(_tile_dim, dim, ijk, idx, _is_dof, _a_diag, _a_x, _a_y, _a_z, _b, _x);
    }
}

__global__ void RestrictKernel(float* _coarse_b, const float* _r, int3 _coarse_tile_dim,
    int3 _fine_tile_dim)
{
    int tile_idx = blockIdx.x;
    int3 tile_ijk = TileIdxToIjk(_coarse_tile_dim, tile_idx);
    int t_id = threadIdx.x;
    for (int i = 0; i < 4; i++) {
        int voxel_idx = i * 128 + t_id;
        int3 v = VoxelIdxToIjk(voxel_idx);
        int3 cijk = { tile_ijk.x * 8 + v.x, tile_ijk.y * 8 + v.y, tile_ijk.z * 8 + v.z };
        float s = 0.0f;
        for (int a = 0; a < 2; a++)
            for (int b = 0; b < 2; b++)
                for (int c = 0; c < 2; c++)
                    s += _r[IjkToIdx(_fine_tile_dim, { cijk.x * 2 + a, cijk.y * 2 + b, cijk.z * 2 + c })];
        _coarse_b[tile_idx * 512 + voxel_idx] = s * 0.125f;
    }
}


void Poisson::ResidualRestrictAsync(std::shared_ptr<CuMemory<float>> _coarse_b,
    int3 _coarse_tile_dim, cudaStream_t _stream)
{
    int tile_num = Prod(tile_dim_);
    ResidualKernel<<<tile_num, 128, 0, _stream>>>(buffer_->dev_ptr_, x_->dev_ptr_, tile_dim_,
        is_dof_->dev_ptr_, a_diag_->dev_ptr_, a_x_->dev_ptr_, a_y_->dev_ptr_, a_z_->dev_ptr_,
        b_->dev_ptr_);
    RestrictKernel<<<Prod(_coarse_tile_dim), 128, 0, _stream>>>(_coarse_b->dev_ptr_,
        buffer_->dev_ptr_, _coarse_tile_dim, tile_dim_);
}


__global__ void DivKernel(float* _dst, const float* _src1, const float* _src2, const float _eps)
{
    _dst[0] = _src1[0] / (_src2[0] + _eps);
}

void DivideAsync(std::shared_ptr<CuMemory<float>> _dst, const std::shared_ptr<CuMemory<float>> _src1,
    const std::shared_ptr<CuMemory<float>> _src2, const float _eps, cudaStream_t _stream)
{
    float* dst = _dst->dev_ptr_;
    const float* src1 = _src1->dev_ptr_;
    const float* src2 = _src2->dev_ptr_;
    DivKernel<<<1, 1, 0, _stream>>>(dst, src1, src2, _eps);
}

__global__ void DotTileKernel(float* _dot_buffer, int3 _tile_dim, const char* _is_dof,
    const float* _src1, const float* _src2)
{
    int tile_idx = blockIdx.x;
    int t_id = threadIdx.x;
    float mul[4];
    for (int i = 0; i < 4; i++) {
        int idx = tile_idx * 512 + i * 128 + t_id;
        mul[i] = _is_dof[idx] ? _src1[idx] * _src2[idx] : 0.0f;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(mul);
    if (t_id == 0)
        _dot_buffer[tile_idx] = sum;
}

// x += alpha p and r -= alpha Ap on the DoFs, with each tile's part of the sum of r.
__global__ void XRUpdateSumKernel(float* _x, float* _r, float* _dot_buffer, int3 _tile_dim,
    const char* _is_dof, const float* _coef, const float* _p, const float* _ap)
{
    int tile_idx = blockIdx.x;
    int t_id = threadIdx.x;
    float coef = _coef[0];
    float v[4];
    for (int i = 0; i < 4; i++) {
        int idx = tile_idx * 512 + i * 128 + t_id;
        float t = 0.0f;
        if (_is_dof[idx]) {
            _x[idx] = coef * _p[idx] + _x[idx];
            t = -coef * _ap[idx] + _r[idx];
            _r[idx] = t;
        }
        v[i] = t;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(v);
    if (t_id == 0)
        _dot_buffer[tile_idx] = sum;
}

// Each tile's part of the sum of _src over the DoFs.
__global__ void SumTileKernel(float* _dot_buffer, int3 _tile_dim, const char* _is_dof,
    const float* _src)
{
    int tile_idx = blockIdx.x;
    int t_id = threadIdx.x;
    float v[4];
    for (int i = 0; i < 4; i++) {
        int idx = tile_idx * 512 + i * 128 + t_id;
        v[i] = _is_dof[idx] ? _src[idx] : 0.0f;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(v);
    if (t_id == 0)
        _dot_buffer[tile_idx] = sum;
}

// _dst -= mean on the DoFs, with each tile's part of the new _dst . _dst.
__global__ void RecenterDotKernel(float* _dst, float* _dot_buffer, int3 _tile_dim,
    const char* _is_dof, const float* _mean)
{
    int tile_idx = blockIdx.x;
    int t_id = threadIdx.x;
    float mean = _mean[0];
    float v[4];
    for (int i = 0; i < 4; i++) {
        int idx = tile_idx * 512 + i * 128 + t_id;
        float t = 0.0f;
        if (_is_dof[idx]) {
            t = _dst[idx] - mean;
            _dst[idx] = t;
        }
        v[i] = t * t;
    }
    using BlockReduce = cub::BlockReduce<float, 128>;
    __shared__ typename BlockReduce::TempStorage temp_storage;
    float sum = BlockReduce(temp_storage).Sum(v);
    if (t_id == 0)
        _dot_buffer[tile_idx] = sum;
}

void AMGPCG::DotSumAsync(std::shared_ptr<CuMemory<float>> _dst, cudaStream_t _stream)
{
    int tile_num = Prod(tile_dim_);
    void* d_temp_storage = (void*)(dot_tmp_->dev_ptr_);
    size_t temp_storage_bytes = dot_tmp_->size_;
    const float* dot_buffer = dot_buffer_->dev_ptr_;
    float* dst = _dst->dev_ptr_;
    cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, dot_buffer, dst, tile_num, _stream);
}

float AMGPCG::FetchScalar(const std::shared_ptr<CuMemory<float>> _src, cudaStream_t _stream)
{
    ck(cudaMemcpyAsync(h_scalar_, _src->dev_ptr_, sizeof(float), cudaMemcpyDeviceToHost,
           _stream), "D2H scalar");
    ck(cudaStreamSynchronize(_stream), "cudaStreamSynchronize");
    return h_scalar_[0];
}

// PCG from x = 0 on the tiled system whose right-hand side level 0's b_ holds (it becomes the
// residual), with n_dof_ already counted. Leaves the zero-mean solution in _x_out, in the
// input's row-major layout, zero off the DoFs, and returns the iterations taken. The
// recurrence residual only proposes convergence: the true residual of the unpacked x, on the
// input arrays, decides it, and restarts CG from itself when it is not yet below tol.
int AMGPCG::SolveToToleranceAsync(float _tol, int _max_iter, int3 _dim, const float* _a_diag,
    const float* _a_x, const float* _a_y, const float* _a_z, const float* _b,
    const bool* _is_dof, float* _x_out, cudaStream_t _stream)
{
    const float eps = 1e-20f;
    const int n = _dim.x * _dim.y * _dim.z;
    const int unpack_blocks = (n + 255) / 256;
    Poisson& fine = poisson_vector_[0];
    x_->ClearDevAsync(_stream);

    DotTileAsync(rTr_, fine.b_, fine.b_, _stream);
    const float bnorm = sqrtf(FetchScalar(rTr_, _stream));  // of b as given
    RecenterAsync(fine.b_, _stream);                         // b projected onto the range
    if (!(bnorm > 0.0f) || !(FetchScalar(rTr_, _stream) > 0.0f)) {
        UnpackTiledKernel<<<unpack_blocks, 256, 0, _stream>>>(tile_dim_, _dim, x_->dev_ptr_,
            fine.is_dof_->dev_ptr_, _x_out);
        return 0;
    }
    const float threshold = _tol * bnorm;

    int iter = 0;
    for (int restart = 0; restart < kMaxRestarts; restart++) {
        VcycleDotAsync(_stream);
        DotSumAsync(old_zTr_, _stream);
        bool first = true;  // p = z, with no previous direction
        while (iter < _max_iter) {
            // p = z + beta p (z is level 0's x_), fused into Ap and p . Ap
            fine.LaplacianDotAsync(Ap_, dot_buffer_, p_, fine.x_, beta_, first, p2_, _stream);
            p_.swap(p2_);
            first = false;
            DotSumAsync(pAp_, _stream);
            DivideAsync(alpha_, old_zTr_, pAp_, eps, _stream);
            XRUpdateRecenterDotAsync(rTr_, _stream);
            iter++;
            if (sqrtf(FetchScalar(rTr_, _stream)) < threshold)
                break;
            VcycleDotAsync(_stream);
            DotSumAsync(new_zTr_, _stream);
            DivideAsync(beta_, new_zTr_, old_zTr_, eps, _stream);
            old_zTr_.swap(new_zTr_);
        }
        RecenterAsync(x_, _stream);  // the zero-mean representative
        UnpackTiledKernel<<<unpack_blocks, 256, 0, _stream>>>(tile_dim_, _dim, x_->dev_ptr_,
            fine.is_dof_->dev_ptr_, _x_out);
        TrueResidualKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(tile_dim_, _dim, _a_diag, _a_x,
            _a_y, _a_z, _b, _is_dof, _x_out, fine.b_->dev_ptr_, dot_buffer_->dev_ptr_);
        DotSumAsync(rTr_, _stream);
        if (sqrtf(FetchScalar(rTr_, _stream)) < threshold || iter >= _max_iter)
            break;
        RecenterAsync(fine.b_, _stream);  // restart from the true residual, kept mean-free
    }
    return iter;
}

void AMGPCG::DotTileAsync(std::shared_ptr<CuMemory<float>> _dst,
    const std::shared_ptr<CuMemory<float>> _src1, const std::shared_ptr<CuMemory<float>> _src2,
    cudaStream_t _stream)
{
    DotTileKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(dot_buffer_->dev_ptr_, tile_dim_,
        poisson_vector_[0].is_dof_->dev_ptr_, _src1->dev_ptr_, _src2->dev_ptr_);
    DotSumAsync(_dst, _stream);
}

// x += alpha p, r -= alpha Ap, then r -= its mean over the DoFs; _dot_dst = r . r.
void AMGPCG::XRUpdateRecenterDotAsync(std::shared_ptr<CuMemory<float>> _dot_dst,
    cudaStream_t _stream)
{
    Poisson& fine = poisson_vector_[0];
    XRUpdateSumKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(x_->dev_ptr_, fine.b_->dev_ptr_,
        dot_buffer_->dev_ptr_, tile_dim_, fine.is_dof_->dev_ptr_, alpha_->dev_ptr_,
        p_->dev_ptr_, Ap_->dev_ptr_);
    DotSumAsync(sum_, _stream);
    DivideAsync(mean_, sum_, n_dof_, 0.0f, _stream);
    RecenterDotKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(fine.b_->dev_ptr_,
        dot_buffer_->dev_ptr_, tile_dim_, fine.is_dof_->dev_ptr_, mean_->dev_ptr_);
    DotSumAsync(_dot_dst, _stream);
}

// mean_ = the mean of _src over the DoFs (n_dof_ of them).
void AMGPCG::MeanAsync(const std::shared_ptr<CuMemory<float>> _src, cudaStream_t _stream)
{
    SumTileKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(dot_buffer_->dev_ptr_, tile_dim_,
        poisson_vector_[0].is_dof_->dev_ptr_, _src->dev_ptr_);
    DotSumAsync(sum_, _stream);
    DivideAsync(mean_, sum_, n_dof_, 0.0f, _stream);
}

// _vec -= its mean over the DoFs (rTr_ receives the new _vec . _vec).
void AMGPCG::RecenterAsync(std::shared_ptr<CuMemory<float>> _vec, cudaStream_t _stream)
{
    MeanAsync(_vec, _stream);
    RecenterDotKernel<<<Prod(tile_dim_), 128, 0, _stream>>>(_vec->dev_ptr_,
        dot_buffer_->dev_ptr_, tile_dim_, poisson_vector_[0].is_dof_->dev_ptr_,
        mean_->dev_ptr_);
    DotSumAsync(rTr_, _stream);
}

    class PoissonNeumann
    {
    public:
        // ===== Fixed: do not modify input(), exec(), output(), the destructor,
        // ck(), the bindings or the members input() sets. =====

        // (1) input: validate the arrays, keep the scalars, copy each input
        // array into a device buffer of the same layout, allocate a device
        // buffer for each output, then call allocate().
        void input(py::array_t<float, py::array::c_style> a_diag,
                   py::array_t<float, py::array::c_style> a_x,
                   py::array_t<float, py::array::c_style> a_y,
                   py::array_t<float, py::array::c_style> a_z,
                   py::array_t<float, py::array::c_style> b,
                   py::array_t<bool, py::array::c_style> is_dof,
                   float tol)
        {
            auto bd = a_diag.request(), bx = a_x.request(), by = a_y.request(),
                 bz = a_z.request(), bb = b.request(), bm = is_dof.request();
            if (bd.ndim != 3)
                throw std::runtime_error("a_diag must have shape (res_x, res_y, res_z)");
            auto same = [&](const py::buffer_info &o) {
                return o.ndim == 3 && o.shape[0] == bd.shape[0] &&
                       o.shape[1] == bd.shape[1] && o.shape[2] == bd.shape[2];
            };
            if (!same(bx))
                throw std::runtime_error("a_x must have shape (res_x, res_y, res_z)");
            if (!same(by))
                throw std::runtime_error("a_y must have shape (res_x, res_y, res_z)");
            if (!same(bz))
                throw std::runtime_error("a_z must have shape (res_x, res_y, res_z)");
            if (!same(bb))
                throw std::runtime_error("b must have shape (res_x, res_y, res_z)");
            if (!same(bm))
                throw std::runtime_error("is_dof must have shape (res_x, res_y, res_z)");
            res_x_ = static_cast<int>(bd.shape[0]);
            res_y_ = static_cast<int>(bd.shape[1]);
            res_z_ = static_cast<int>(bd.shape[2]);
            num_cells_ = static_cast<size_t>(res_x_) * res_y_ * res_z_;
            tol_ = tol;

            const size_t fbytes = sizeof(float) * num_cells_;
            const size_t mbytes = sizeof(bool) * num_cells_;
            ck(cudaMalloc(&d_a_diag_, fbytes), "cudaMalloc a_diag");
            ck(cudaMalloc(&d_a_x_, fbytes), "cudaMalloc a_x");
            ck(cudaMalloc(&d_a_y_, fbytes), "cudaMalloc a_y");
            ck(cudaMalloc(&d_a_z_, fbytes), "cudaMalloc a_z");
            ck(cudaMalloc(&d_b_, fbytes), "cudaMalloc b");
            ck(cudaMalloc(&d_is_dof_, mbytes), "cudaMalloc is_dof");
            ck(cudaMalloc(&d_x_, fbytes), "cudaMalloc x");
            ck(cudaMemcpy(d_a_diag_, bd.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_diag");
            ck(cudaMemcpy(d_a_x_, bx.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_x");
            ck(cudaMemcpy(d_a_y_, by.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_y");
            ck(cudaMemcpy(d_a_z_, bz.ptr, fbytes, cudaMemcpyHostToDevice), "H2D a_z");
            ck(cudaMemcpy(d_b_, bb.ptr, fbytes, cudaMemcpyHostToDevice), "H2D b");
            ck(cudaMemcpy(d_is_dof_, bm.ptr, mbytes, cudaMemcpyHostToDevice), "H2D is_dof");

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
        // array, of shape (res_x, res_y, res_z).
        void output(py::array_t<float, py::array::c_style> x)
        {
            auto bx = x.request();
            if (bx.ndim != 3 || bx.shape[0] != res_x_ || bx.shape[1] != res_y_ ||
                bx.shape[2] != res_z_)
                throw std::runtime_error("x must have shape (res_x, res_y, res_z)");
            ck(cudaMemcpy(bx.ptr, d_x_, sizeof(float) * num_cells_, cudaMemcpyDeviceToHost),
               "D2H x");
        }

        ~PoissonNeumann()
        {
            release();
            cudaFree(d_a_diag_);
            cudaFree(d_a_x_);
            cudaFree(d_a_y_);
            cudaFree(d_a_z_);
            cudaFree(d_b_);
            cudaFree(d_is_dof_);
            cudaFree(d_x_);
        }

    private:
        // ----- Set by input(): read them, do not reassign them. -----
        int res_x_ = 0, res_y_ = 0, res_z_ = 0;
        size_t num_cells_ = 0; // res_x_ * res_y_ * res_z_
        float tol_ = 0.0f;

        // Input device buffers, laid out exactly as a_diag, a_x, a_y, a_z and
        // b: float32, (res_x, res_y, res_z), row-major. compute() may
        // overwrite them.
        float *d_a_diag_ = nullptr;
        float *d_a_x_ = nullptr;
        float *d_a_y_ = nullptr;
        float *d_a_z_ = nullptr;
        float *d_b_ = nullptr;

        // Input device buffer, laid out exactly as is_dof: bool (one byte per
        // cell), (res_x, res_y, res_z), row-major. compute() may overwrite it.
        bool *d_is_dof_ = nullptr;

        // Output device buffer, laid out exactly as x: float32,
        // (res_x, res_y, res_z), row-major. compute() writes the result here,
        // zero at every non-DoF cell.
        float *d_x_ = nullptr;

        // ===== The reference's allocate(), compute() and release(). =====

        void allocate()
        {
            dim_ = { res_x_, res_y_, res_z_ };
            // Whole 8^3 tiles, then as many levels as the smallest tile extent allows, each
            // extent padded to a multiple of 2^(levels-1) so every level halves exactly; fewer
            // levels when that padding would grow the tiled volume by more than a half.
            const int3 td = { (res_x_ + 7) / 8, (res_y_ + 7) / 8, (res_z_ + 7) / 8 };
            int levels = 1;
            while ((2 << (levels - 1)) <= std::min(td.x, std::min(td.y, td.z))) levels++;
            for (;; levels--) {
                const int m = 1 << (levels - 1);
                tile_dim_ = { (td.x + m - 1) / m * m, (td.y + m - 1) / m * m,
                              (td.z + m - 1) / m * m };
                if (levels == 1 ||
                    2.0 * Prod(tile_dim_) <= 3.0 * Prod(td))
                    break;
            }
            solver_ = std::make_unique<AMGPCG>(tile_dim_, levels);
        }

        void compute()
        {
            cudaStream_t stream = 0;
            ::ref_impl::Poisson& lvl = solver_->poisson_vector_[0];
            // repack into the tiled layout and count the active cells on the GPU
            PackTiledKernel<<<Prod(tile_dim_), 128, 0, stream>>>(tile_dim_, dim_, d_a_diag_,
                d_a_x_, d_a_y_, d_a_z_, d_b_, d_is_dof_, lvl.a_diag_->dev_ptr_,
                lvl.a_x_->dev_ptr_, lvl.a_y_->dev_ptr_, lvl.a_z_->dev_ptr_, lvl.b_->dev_ptr_,
                lvl.is_dof_->dev_ptr_, solver_->dot_buffer_->dev_ptr_);
            solver_->DotSumAsync(solver_->n_dof_, stream);
            solver_->BuildAsync(stream);
            solver_->SolveToToleranceAsync(tol_, kMaxIter, dim_, d_a_diag_, d_a_x_, d_a_y_,
                d_a_z_, d_b_, d_is_dof_, d_x_, stream);
        }

        void release() { solver_.reset(); }

        static constexpr int kMaxIter = 1000;

        std::unique_ptr<AMGPCG> solver_;
        int3 tile_dim_ = { 0, 0, 0 };
        int3 dim_ = { 0, 0, 0 };
    };

} // namespace ref_impl

PYBIND11_MODULE(poisson_neumann_ref, m)
{
    m.doc() = "pybind11 + CUDA: preconditioned CG solver for a Poisson-type system";

    py::class_<ref_impl::PoissonNeumann>(m, "PoissonNeumann")
        .def(py::init<>())
        .def("input", &ref_impl::PoissonNeumann::input,
             py::arg("a_diag"), py::arg("a_x"), py::arg("a_y"), py::arg("a_z"),
             py::arg("b"), py::arg("is_dof"), py::arg("tol"),
             "Input the system arrays a_diag, a_x, a_y, a_z, the right-hand "
             "side b, the DoF mask is_dof and the relative-residual tolerance,"
             " copy the arrays to the device, keep the scalars, and allocate.")
        .def("exec", &ref_impl::PoissonNeumann::exec,
             "Run the preconditioned CG solve on the GPU, leaving the solution "
             "normalized to zero mean over the active cells, and return its "
             "GPU time in milliseconds (measured with CUDA events around "
             "compute()).")
        .def("output", &ref_impl::PoissonNeumann::output,
             py::arg("x"),
             "Output the solution back into a numpy array, zero at non-DoF "
             "cells.");
}
