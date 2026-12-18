"""Inputs and single-module driver for the pybind11 + CUDA
`solve_constraint_pbf` benchmark."""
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
def _fill_lattice(pos, n, d0, origin):
    """In place: a cubic lattice of n^3 sites at spacing d0, x outermost."""
    for p in prange(n * n * n):
        i = p // (n * n)
        j = (p // n) % n
        k = p % n
        pos[0, p] = origin + (i + 0.5) * d0
        pos[1, p] = origin + (j + 0.5) * d0
        pos[2, p] = origin + (k + 0.5) * d0


def params():
    """The kernel radius, the rest density and the relaxation term."""
    d0 = _FILL / _LAT
    h = _H_OVER_D * d0
    w0 = 315.0 / (64.0 * math.pi * h ** 9)
    g0 = -45.0 / (math.pi * h ** 6)

    reach = int(math.floor(_H_OVER_D)) + 1
    rho0 = 0.0
    grad2 = 0.0
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            for k in range(-reach, reach + 1):
                r = d0 * math.sqrt(i * i + j * j + k * k)
                if r > h:
                    continue
                rho0 += w0 * (h * h - r * r) ** 3
                if r > 0.0:
                    grad2 += (g0 * (h - r) ** 2) ** 2
    eps = _EPS_REL * grad2 / (rho0 * rho0)
    return h, rho0, eps


def init_particles(seed=0):
    """Build the benchmark's particle positions."""
    d0 = _FILL / _LAT
    origin = 0.5 * (_DOM_LEN - _FILL)
    n = _LAT
    total = n * n * n

    pos = np.empty((3, total), dtype=np.float64)
    _fill_lattice(pos, n, d0, origin)

    wl = _WAVE_CELLS * d0
    pos[1] += _WAVE * np.sin(2.0 * math.pi * (pos[1] - origin) / wl) * wl / (2.0 * math.pi)

    rng = np.random.default_rng(seed)
    pos += _JITTER * d0 * (2.0 * rng.random((3, total)) - 1.0)
    np.clip(pos, 0.0, _DOM_LEN, out=pos)

    order = rng.permutation(total)
    return np.ascontiguousarray(pos[:, order].astype(np.float32))


_DOM_LEN = 100.0   # the domain is the cube [0, _DOM_LEN]^3
_FILL = 80.0       # edge of the fluid block, centred in the domain
_LAT = 160         # lattice sites per axis, so _LAT^3 particles
_H_OVER_D = 2.0    # kernel radius in lattice spacings (~33 neighbours)
_WAVE = 0.3        # amplitude of the density modulation along y
_WAVE_CELLS = 16   # its wavelength, in lattice spacings
_JITTER = 0.15     # lattice-spacing jitter, to break the lattice's symmetry
_EPS_REL = 1.0
_SEED = 0
_NUM_ITERS = 5     # solver iterations, the usual number for PBF

_CORR_K = 0.1
_CORR_DQ_OVER_H = 0.2
_CORR_N = 4


def _inputs():
    """Build the benchmark's particle positions."""
    return init_particles(seed=_SEED)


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

    Returns (ms, o_p) -- GPU time in milliseconds and the particle positions
    after the solve. Prints nothing."""
    module = _load_ext(folder, name)
    par_p = _inputs()
    h, rho0, eps = params()

    def prepare():
        solver = module.SolveConstraintPbf()
        solver.input(par_p, h=h, rho0=rho0, eps=eps,
                     corr_k=_CORR_K, corr_dq=_CORR_DQ_OVER_H * h, corr_n=_CORR_N,
                     dom_len=_DOM_LEN, num_iters=_NUM_ITERS)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    solver.output(o_p)
    return ms, o_p
