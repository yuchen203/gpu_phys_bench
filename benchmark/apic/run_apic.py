"""Inputs and single-module driver for the pybind11 + CUDA `apic` benchmark."""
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
def _fill_positions(pos, nx, ny, nz, per_cell, eps):
    """In place: turn uniform [0,1) samples into jittered positions in cell
    units, over a block of nx x ny x nz cells anchored at the origin. Column p
    belongs to cell p // per_cell, x outermost."""
    total = pos.shape[1]
    span = 0.5 - 2.0 * eps
    for p in prange(total):
        cid = p // per_cell
        i = cid // (ny * nz)
        j = (cid // nz) % ny
        k = cid % nz
        for d in range(3):
            r = pos[d, p] * 2.0
            half = 0.0 if r < 1.0 else 0.5
            if r >= 1.0:
                r -= 1.0
            pos[d, p] = half + eps + span * r
        pos[0, p] += i
        pos[1, p] += j
        pos[2, p] += k


@njit(cache=True, parallel=True, fastmath=False)
def _swirl_velocity(pos, vel, cx, cy, cz, hx, hy, hz, speed, zfade, wsmall):
    """In place: a swirl about the z axis through the middle of the column,
    faded toward the two z faces, plus a smaller z component. Smooth on the
    scale of the column, so neighbouring particles agree."""
    n = pos.shape[1]
    for p in prange(n):
        a = (pos[0, p] - cx) / hx
        b = (pos[1, p] - cy) / hy
        c = (pos[2, p] - cz) / hz
        g = math.cos(zfade * math.pi * c)
        vel[0, p] = -speed * b * g
        vel[1, p] = speed * a * g
        vel[2, p] = wsmall * speed * math.sin(math.pi * a) * math.sin(math.pi * b)


def init_particles(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's particle set: a block of water released in mid-air."""
    ds = len_y / res_y

    nx = int(round(_DAM_X * res_x))
    ny = int(round(_DAM_Y * res_y))
    nz = int(round(_DAM_Z * res_z))
    ox = int(round(_GAP * res_x))
    oy = int(round(_GAP * res_y))
    oz = int(round(_GAP * res_z))
    total = nx * ny * nz * _PER_CELL

    rng = np.random.default_rng(seed)
    par_p = rng.random((3, total), dtype=np.float32)
    _fill_positions(par_p, nx, ny, nz, _PER_CELL, _EPS)
    par_p[0] += np.float32(ox)
    par_p[1] += np.float32(oy)
    par_p[2] += np.float32(oz)

    margin = 0.5 + _EPS
    keep = ((par_p[0] > margin) & (par_p[0] < res_x - margin)
            & (par_p[1] > margin) & (par_p[1] < res_y - margin)
            & (par_p[2] > margin) & (par_p[2] < res_z - margin))
    par_p = np.ascontiguousarray(par_p[:, keep])
    par_p = np.ascontiguousarray(par_p[:, rng.permutation(par_p.shape[1])])

    par_u = np.empty_like(par_p)
    _swirl_velocity(par_p, par_u,
                    ox + 0.5 * nx, oy + 0.5 * ny, oz + 0.5 * nz,
                    0.5 * nx, 0.5 * ny, 0.5 * nz,
                    _SPEED, _ZFADE, _WSMALL)
    par_p *= np.float32(ds)          # cell units -> physical units

    n = par_p.shape[1]
    par_c = ((2.0 * rng.random((3, 3, n), dtype=np.float32) - np.float32(1.0))
             * np.float32(_C_SCALE / ds)).astype(np.float32)
    return par_p, np.ascontiguousarray(par_u), np.ascontiguousarray(par_c)


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_PER_CELL = 8      # particles seeded per cell
_EPS = 0.01        # jitter margin, in cells, kept clear of each cell boundary

_DAM_X = 0.45
_DAM_Y = 0.65
_DAM_Z = 0.85
_GAP = 0.05

_SPEED = 1.0
_ZFADE = 0.5
_WSMALL = 0.3

_C_SCALE = 1.0

_DT = 0.00225      # timestep
_GRAVITY = 9.8     # magnitude of the acceleration along -y
_TOL = 1e-5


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
    """Run one compiled module from <folder>/<name>.so, so that any two see the
    same particles and the same timing protocol.

    Returns (ms, (o_p, o_u, o_c)) -- GPU time in milliseconds and the particle
    state after the step. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_u, par_c = _inputs()
    res_x, res_y, res_z = _RES

    def prepare():
        step = module.Apic()
        step.input(par_p, par_u, par_c, res_x=res_x, res_y=res_y, res_z=res_z,
                   len_y=_LEN_Y, dt=_DT, gravity=_GRAVITY, tol=_TOL)
        return step

    ms, step = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    o_u = np.empty_like(par_u)
    o_c = np.empty_like(par_c)
    step.output(o_p, o_u, o_c)
    return ms, (o_p, o_u, o_c)
