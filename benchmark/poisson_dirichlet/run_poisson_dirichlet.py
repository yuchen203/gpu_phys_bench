"""Inputs and single-module driver for the pybind11 + CUDA `poisson_dirichlet`
benchmark."""
import importlib.util
import os

import numpy as np
from numba import njit, prange


def _load_ext(folder, name):
    """Load <folder>/<name>.so by path, without touching sys.path."""
    so_path = os.path.abspath(os.path.join(folder, name + ".so"))
    spec = importlib.util.spec_from_file_location(name, so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    loaded = os.path.abspath(getattr(mod, "__file__", None) or so_path)
    if loaded != so_path:
        raise RuntimeError(
            "%s.so was already loaded in this process from %s, so the build at "
            "%s was ignored: CPython caches extension modules by name and hands "
            "back the first. Every result would silently be the first build's. "
            "Load each build in a separate process."
            % (name, loaded, so_path))
    return mod


_COEF_LO = 0.1
_COEF_HI = 1.0


def make_coefs(res_x, res_y, res_z, seed=0):
    """The per-face conductances (kx, ky, kz), uniform in [_COEF_LO, _COEF_HI]."""
    rng = np.random.default_rng([seed, 1])
    lo, hi = np.float32(_COEF_LO), np.float32(_COEF_HI)
    kx = rng.uniform(lo, hi, size=(res_x + 1, res_y, res_z)).astype(np.float32)
    ky = rng.uniform(lo, hi, size=(res_x, res_y + 1, res_z)).astype(np.float32)
    kz = rng.uniform(lo, hi, size=(res_x, res_y, res_z + 1)).astype(np.float32)
    return kx, ky, kz


@njit(cache=True, parallel=True, fastmath=False)
def _fill_lhs(a_diag, a_x, a_y, a_z, is_dof, kx, ky, kz):
    nx, ny, nz = a_diag.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not is_dof[i, j, k]:
                    a_diag[i, j, k] = 0.0
                    a_x[i, j, k] = 0.0
                    a_y[i, j, k] = 0.0
                    a_z[i, j, k] = 0.0
                    continue

                a_diag[i, j, k] = (kx[i, j, k] + kx[i + 1, j, k]
                                   + ky[i, j, k] + ky[i, j + 1, k]
                                   + kz[i, j, k] + kz[i, j, k + 1])
                a_x[i, j, k] = -kx[i + 1, j, k] if (i < nx - 1 and is_dof[i + 1, j, k]) else 0.0
                a_y[i, j, k] = -ky[i, j + 1, k] if (j < ny - 1 and is_dof[i, j + 1, k]) else 0.0
                a_z[i, j, k] = -kz[i, j, k + 1] if (k < nz - 1 and is_dof[i, j, k + 1]) else 0.0


@njit(cache=True, parallel=True, fastmath=False)
def _apply_a(a_diag, a_x, a_y, a_z, is_dof, x, out):
    """out = A x over the active set, skipping couplings that leave the grid."""
    nx, ny, nz = x.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not is_dof[i, j, k]:
                    out[i, j, k] = 0.0
                    continue
                v = a_diag[i, j, k] * x[i, j, k]
                if i > 0:
                    v += a_x[i - 1, j, k] * x[i - 1, j, k]
                if i < nx - 1:
                    v += a_x[i, j, k] * x[i + 1, j, k]
                if j > 0:
                    v += a_y[i, j - 1, k] * x[i, j - 1, k]
                if j < ny - 1:
                    v += a_y[i, j, k] * x[i, j + 1, k]
                if k > 0:
                    v += a_z[i, j, k - 1] * x[i, j, k - 1]
                if k < nz - 1:
                    v += a_z[i, j, k] * x[i, j, k + 1]
                out[i, j, k] = v


def make_is_dof(res_x, res_y, res_z):
    """The active set: a slab covering the low half of the x axis."""
    is_dof = np.zeros((res_x, res_y, res_z), dtype=bool)
    is_dof[: res_x // 2] = True
    return is_dof


def make_x_ref(res_x, res_y, res_z, is_dof, seed=0):
    """The field b is manufactured from: a ramp over the flattened index plus
    uniform noise, zeroed outside the active set. Deterministic in `seed`."""
    shape = (res_x, res_y, res_z)
    n = res_x * res_y * res_z
    rng = np.random.default_rng(seed)
    ramp = np.arange(n, dtype=np.float32).reshape(shape) / np.float32(n)
    noise = rng.uniform(-1.0, 0.0, size=shape).astype(np.float32)
    return np.where(is_dof, ramp + noise, 0.0).astype(np.float32)


def init_poisson_system(res_x, res_y, res_z, seed=0):
    """Build the benchmark's linear system A x = b over the active set."""
    shape = (res_x, res_y, res_z)
    is_dof = make_is_dof(res_x, res_y, res_z)

    a_diag = np.empty(shape, dtype=np.float32)
    a_x = np.empty(shape, dtype=np.float32)
    a_y = np.empty(shape, dtype=np.float32)
    a_z = np.empty(shape, dtype=np.float32)
    _fill_lhs(a_diag, a_x, a_y, a_z, is_dof, *make_coefs(res_x, res_y, res_z, seed))

    x_ref = make_x_ref(res_x, res_y, res_z, is_dof, seed)

    b = np.empty(shape, dtype=np.float32)
    _apply_a(a_diag, a_x, a_y, a_z, is_dof, x_ref, b)
    return a_diag, a_x, a_y, a_z, b, is_dof


_RES = (256, 256, 256)
_TOL = 1e-6
_SEED = 0


def _inputs():
    """Build the benchmark's linear system."""
    return init_poisson_system(*_RES, seed=_SEED)


_WARMUP = 3
_ITERS = 5


def _fastest_ms(prepare):
    """Fastest exec() time over _ITERS calls, after _WARMUP discarded ones."""
    obj = None
    ms = []
    for i in range(_WARMUP + _ITERS):
        obj = None  # free the previous object's device memory first
        obj = prepare()
        t = obj.exec()
        if i >= _WARMUP:
            ms.append(t)
    return min(ms), obj


def run(folder, name):
    """Run one compiled poisson module from <folder>/<name>.so.

    Builds this benchmark's linear system and times the module with the
    protocol above.

    Returns (ms, x) -- GPU time in milliseconds and the solution. Prints
    nothing."""
    module = _load_ext(folder, name)
    a_diag, a_x, a_y, a_z, b, is_dof = _inputs()

    def prepare():
        solver = module.PoissonDirichlet()
        solver.input(a_diag, a_x, a_y, a_z, b, is_dof, tol=_TOL)
        return solver

    ms, solver = _fastest_ms(prepare)

    x = np.empty_like(b)
    solver.output(x)
    return ms, x
