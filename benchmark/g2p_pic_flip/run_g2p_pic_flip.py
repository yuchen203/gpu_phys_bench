"""Inputs and single-module driver for the pybind11 + CUDA `g2p_pic_flip`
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
    return par_p, np.ascontiguousarray(par_u)


def init_grids(res_x, res_y, res_z, seed=0):
    """Build the two MAC velocity grids the update runs between."""
    shapes = ((res_x + 1, res_y, res_z),
              (res_x, res_y + 1, res_z),
              (res_x, res_y, res_z + 1))
    rng = np.random.default_rng(seed)
    return tuple(rng.random(shape, dtype=np.float32)
                 for _ in range(2) for shape in shapes)


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_GRID_SEED = 1     # a stream of its own, so the grids do not follow the particles
_ALPHA = 0.95      # PIC/FLIP blend: 0 is pure PIC, 1 is pure FLIP
_PER_CELL = 8      # particles seeded per cell
_FILL_DIV_X = 4    # particles fill the low 1/4 of the x axis
_EPS = 0.01        # jitter margin, in cells, kept clear of each cell boundary


def _inputs():
    """Build the benchmark's particles and the two grids."""
    par_p, par_u = init_particles(*_RES, _LEN_Y, seed=_SEED)
    return (par_p, par_u) + init_grids(*_RES, seed=_GRID_SEED)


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
    """Run one compiled g2p module from <folder>/<name>.so.

    Drives the module on this file's example inputs with the timing protocol of
    _fastest_ms.

    Returns (ms, o_u) -- GPU time in milliseconds and the updated particle
    velocities. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_u, old_x, old_y, old_z, new_x, new_y, new_z = _inputs()

    def prepare():
        g2p = module.G2pPicFlip()
        g2p.input(par_p, par_u, old_x, old_y, old_z, new_x, new_y, new_z,
                  alpha=_ALPHA, len_y=_LEN_Y)
        return g2p

    ms, g2p = _fastest_ms(prepare)

    o_u = np.empty_like(par_u)
    g2p.output(o_u)
    return ms, o_u
