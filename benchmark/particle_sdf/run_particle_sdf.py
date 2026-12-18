"""Inputs and single-module driver for the pybind11 + CUDA `particle_sdf`
benchmark."""
import importlib.util
import os

import numpy as np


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


def make_cell_mask(res_x, res_y, res_z, ds, centre, radius):
    """The cells whose centre lies inside the sphere, as a boolean array."""
    ax = ((np.arange(res_x, dtype=np.float32) + 0.5) * ds - centre[0]) ** 2
    ay = ((np.arange(res_y, dtype=np.float32) + 0.5) * ds - centre[1]) ** 2
    az = ((np.arange(res_z, dtype=np.float32) + 0.5) * ds - centre[2]) ** 2
    d2 = ax[:, None, None] + ay[None, :, None] + az[None, None, :]
    return d2 < np.float32(radius * radius)


def init_particles(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's particle set."""
    ds = len_y / res_y
    centre = (0.5 * res_x * ds, 0.5 * res_y * ds, 0.5 * res_z * ds)
    mask = make_cell_mask(res_x, res_y, res_z, ds, centre, _RADIUS)

    cells = np.argwhere(mask).astype(np.float32)      # (num_cells, 3)
    rng = np.random.default_rng(seed)
    par_p = np.repeat(cells, _PER_CELL, axis=0)
    par_p += rng.random(par_p.shape, dtype=np.float32)   # uniform inside the cell
    par_p *= np.float32(ds)                              # cell units -> physical

    par_p = par_p[rng.permutation(par_p.shape[0])]
    return np.ascontiguousarray(par_p.T)


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_RADIUS = 0.25   # of the filled ball, in physical units
_PER_CELL = 8    # particles placed in each cell the ball covers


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
    """Run one compiled module from <folder>/<name>.so.

    Drives the module on this file's example inputs with the timing
    protocol above.

    Returns (ms, o_sdf) -- GPU time in milliseconds and the field. Prints
    nothing."""
    module = _load_ext(folder, name)
    par_p = _inputs()
    res_x, res_y, res_z = _RES

    def prepare():
        sdf = module.ParticleSdf()
        sdf.input(par_p, res_x=res_x, res_y=res_y, res_z=res_z, len_y=_LEN_Y)
        return sdf

    ms, sdf = _fastest_ms(prepare)

    o_sdf = np.empty((res_x, res_y, res_z), dtype=np.float32)
    sdf.output(o_sdf)
    return ms, o_sdf
