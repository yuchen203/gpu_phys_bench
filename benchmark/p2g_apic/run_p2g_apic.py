"""Inputs and single-module driver for the pybind11 + CUDA `p2g_apic`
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


@njit(cache=True, parallel=True, fastmath=False)
def _fill_positions(pos, res_y, res_z, per_cell, eps):
    """In place: turn uniform [0,1) samples into jittered positions in cell units."""
    total = pos.shape[1]
    span = 1.0 - 2.0 * eps
    cells_yz = res_y * res_z
    for p in prange(total):
        cid = p // per_cell
        i = cid // cells_yz
        j = (cid // res_z) % res_y
        k = cid % res_z
        pos[0, p] = i + eps + span * pos[0, p]
        pos[1, p] = j + eps + span * pos[1, p]
        pos[2, p] = k + eps + span * pos[2, p]


def init_particles(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's particle set."""
    ds = len_y / res_y
    n_cells = (res_x // _FILL_DIV_X) * res_y * res_z
    total = n_cells * _PER_CELL

    rng = np.random.default_rng(seed)
    par_p = rng.random((3, total), dtype=np.float32)
    _fill_positions(par_p, res_y, res_z, _PER_CELL, _EPS)

    margin = 0.5 + _EPS
    keep = ((par_p[0] > margin) & (par_p[0] < res_x - margin)
            & (par_p[1] > margin) & (par_p[1] < res_y - margin)
            & (par_p[2] > margin) & (par_p[2] < res_z - margin))
    par_p = par_p[:, keep]

    par_p = np.ascontiguousarray(par_p[:, rng.permutation(par_p.shape[1])])
    par_p *= np.float32(ds)          # cell units -> physical units

    num_particles = par_p.shape[1]
    par_u = (2.0 * rng.random((3, num_particles), dtype=np.float32)
             - np.float32(1.0)).astype(np.float32)

    par_c = ((2.0 * rng.random((3, 3, num_particles), dtype=np.float32)
              - np.float32(1.0)) * np.float32(_C_SCALE / ds)).astype(np.float32)
    return par_p, np.ascontiguousarray(par_u), np.ascontiguousarray(par_c)


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_PER_CELL = 8      # particles seeded per cell
_FILL_DIV_X = 4    # particles fill the low 1/4 of the x axis
_EPS = 0.01        # jitter margin, in cells, kept clear of each cell boundary
_C_SCALE = 1.0     # affine matrix magnitude, in units of 1/ds (see init_particles)


def _inputs():
    """Build the benchmark's particles."""
    return init_particles(*_RES, _LEN_Y, seed=_SEED)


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
    """Run one compiled p2g module from <folder>/<name>.so.

    Drives the module on this file's example inputs with the timing protocol of
    _fastest_ms.

    Returns (ms, (o_x, o_y, o_z)) -- GPU time in milliseconds and the MAC grid
    velocity fields. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_u, par_c = _inputs()
    res_x, res_y, res_z = _RES

    def prepare():
        p2g = module.P2gApic()
        p2g.input(par_p, par_u, par_c, res_x=res_x, res_y=res_y, res_z=res_z,
                  len_y=_LEN_Y)
        return p2g

    ms, p2g = _fastest_ms(prepare)

    o_x = np.empty((res_x + 1, res_y, res_z), dtype=np.float32)
    o_y = np.empty((res_x, res_y + 1, res_z), dtype=np.float32)
    o_z = np.empty((res_x, res_y, res_z + 1), dtype=np.float32)
    p2g.output(o_x, o_y, o_z)
    return ms, (o_x, o_y, o_z)
