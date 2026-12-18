"""Inputs and single-module driver for the pybind11 + CUDA
`velocity_gradient_mpm` benchmark."""
import importlib.util
import math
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


@njit(cache=True, parallel=True, fastmath=False)
def _fill_lattice(pos, nx, ny, nz, ox, oy, oz, h):
    """In place: lattice positions in physical units, x outermost."""
    for p in prange(nx * ny * nz):
        i = p // (ny * nz)
        j = (p // nz) % ny
        k = p % nz
        pos[0, p] = ox + (i + 0.5) * h
        pos[1, p] = oy + (j + 0.5) * h
        pos[2, p] = oz + (k + 0.5) * h


def init_particles(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's particle set."""
    ds = len_y / res_y
    k_lat = round(_PPC ** (1.0 / 3.0))
    assert k_lat ** 3 == _PPC, "_PPC must be a perfect cube"
    h = ds / k_lat

    s = _STRETCH
    f0 = np.array([s, 1.0 / math.sqrt(s), 1.0 / math.sqrt(s)])
    n_lat = np.maximum(np.round(_SIDE * f0 / h).astype(np.int64), 1)
    centre = 0.5 * np.array([res_x, res_y, res_z]) * ds
    origin = centre - 0.5 * n_lat * h

    total = int(np.prod(n_lat))
    par_p = np.empty((3, total), dtype=np.float32)
    _fill_lattice(par_p, int(n_lat[0]), int(n_lat[1]), int(n_lat[2]),
                  origin[0], origin[1], origin[2], h)

    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(par_p[:, rng.permutation(total)])


def init_grid_velocity(res_x, res_y, res_z, seed=0):
    """Build the cell-centered velocity field: three C-contiguous float32
    arrays of shape (res_x, res_y, res_z), drawn uniformly from [-1, 1).
    Deterministic in `seed`."""
    rng = np.random.default_rng(seed)
    return tuple(2.0 * rng.random((res_x, res_y, res_z), dtype=np.float32)
                 - np.float32(1.0) for _ in range(3))


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_GRID_SEED = 1    # a stream of its own, so the grid does not follow the shuffle
_PPC = 8          # particles per grid cell (a 2x2x2 sub-cell lattice)
_SIDE = 0.5       # undeformed body edge length, in physical units
_STRETCH = 1.25   # isochoric stretch applied along x


def _inputs():
    """Build the benchmark's particles and velocity field."""
    par_p = init_particles(*_RES, _LEN_Y, seed=_SEED)
    return (par_p,) + init_grid_velocity(*_RES, seed=_GRID_SEED)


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
    """Run one compiled module from <folder>/<name>.so.

    Drives the module on this file's example inputs with the timing protocol of
    _fastest_ms.

    Returns (ms, o_grad) -- GPU time in milliseconds and the per-particle
    velocity gradients, shape (9, num_particles) with row 3*a + b holding
    d(v_a)/d(x_b). Prints nothing."""
    module = _load_ext(folder, name)
    par_p, u_x, u_y, u_z = _inputs()

    def prepare():
        vg = module.VelocityGradientMpm()
        vg.input(par_p, u_x, u_y, u_z, len_y=_LEN_Y)
        return vg

    ms, vg = _fastest_ms(prepare)

    o_grad = np.empty((9, par_p.shape[1]), dtype=np.float32)
    vg.output(o_grad)
    return ms, o_grad
