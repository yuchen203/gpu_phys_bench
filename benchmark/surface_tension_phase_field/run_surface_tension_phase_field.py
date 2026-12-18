"""Inputs and single-module driver for the pybind11 + CUDA
`surface_tension_phase_field` benchmark."""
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


@njit(cache=True, fastmath=False)
def _rand01(k):
    """A deterministic per-index uniform, from a splitmix hash."""
    x = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(40)) / 16777216.0


@njit(cache=True, parallel=True, fastmath=False)
def _fill_phi(phi, rx, ry, rz, cx, cy, cz, rad, width, reach):
    """The order parameter: a tanh profile in the signed distance to the
    nearest drop surface, negative inside a drop."""
    for c in prange(rx * ry * rz):
        phi[c] = np.float32(1.0)
    for s in range(cx.shape[0]):
        r = rad[s]
        span = int(r + reach) + 1
        n0 = 2 * span + 1
        for t in prange(n0 * n0 * n0):
            di = t // (n0 * n0) - span
            dj = (t // n0) % n0 - span
            dk = t % n0 - span
            d2 = float(di * di + dj * dj + dk * dk)
            if d2 > (r + reach) * (r + reach):
                continue
            d = math.sqrt(d2) - r
            i = (cx[s] + di) % rx
            j = (cy[s] + dj) % ry
            k = (cz[s] + dk) % rz
            c = (i * ry + j) * rz + k
            t = np.float32(math.tanh(2.0 * d / width))
            v = np.float32(0.5) * (np.float32(1.0) + t)
            if v < phi[c]:
                phi[c] = v


def _place_drops(rx, ry, rz, n_try, r_lo, r_hi, gap, seed):
    """Drop centres and radii, placed by rejection so that no two surfaces come
    within `gap` cells of each other across the periodic grid."""
    cx = np.empty(0); cy = np.empty(0); cz = np.empty(0); rad = np.empty(0)
    for t in range(n_try):
        b = (seed * 977 + t) * 7919 + 1
        x = float(int(_rand01(b) * rx))
        y = float(int(_rand01(b + 1) * ry))
        z = float(int(_rand01(b + 2) * rz))
        r = r_lo + (r_hi - r_lo) * _rand01(b + 3)
        if rad.size:
            dx = np.abs(x - cx); dx = np.minimum(dx, rx - dx)
            dy = np.abs(y - cy); dy = np.minimum(dy, ry - dy)
            dz = np.abs(z - cz); dz = np.minimum(dz, rz - dz)
            if np.any(np.sqrt(dx * dx + dy * dy + dz * dz) < r + rad + gap):
                continue
        cx = np.append(cx, x); cy = np.append(cy, y)
        cz = np.append(cz, z); rad = np.append(rad, r)
    return (cx.astype(np.int64), cy.astype(np.int64),
            cz.astype(np.int64), rad.astype(np.float64))


def init_phi(seed=0):
    """Build the benchmark's phase field."""
    rx, ry, rz = _RES
    cx, cy, cz, rad = _place_drops(rx, ry, rz, _N_TRY, _R_LO, _R_HI, _GAP, seed)
    phi = np.empty(rx * ry * rz, dtype=np.float32)
    _fill_phi(phi, rx, ry, rz, cx, cy, cz, rad, _WIDTH, _REACH)
    return phi.reshape(rx, ry, rz)


_RES = (544, 512, 480)   # res_x, res_y, res_z

_SIGMA = 0.02
_WIDTH = 5.0
_BETA = 12.0 * _SIGMA / _WIDTH
_KAPPA = 1.5 * _SIGMA * _WIDTH

_REACH = 5.0 * _WIDTH

_N_TRY = 30000           # placement attempts; how many are accepted is what it is
_R_LO = 16.0
_R_HI = 44.0
_GAP = 6.0 * _WIDTH      # least separation between two drop surfaces, in cells
_SEED = 0


def params():
    """The two free-energy coefficients."""
    return _BETA, _KAPPA


def _inputs():
    """Build the benchmark's phase field."""
    return init_phi(seed=_SEED)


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

    Returns (ms, o_f) -- GPU time in milliseconds and the surface tension
    force, shape (3, res_x, res_y, res_z). Prints nothing."""
    module = _load_ext(folder, name)
    par_phi = _inputs()
    beta, kappa = params()

    def prepare():
        solver = module.SurfaceTensionPhaseField()
        solver.input(par_phi, beta=beta, kappa=kappa)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_f = np.empty((3,) + par_phi.shape, dtype=np.float32)
    solver.output(o_f)
    return ms, o_f
