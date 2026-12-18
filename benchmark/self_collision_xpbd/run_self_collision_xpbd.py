"""Inputs and single-module driver for the pybind11 + CUDA
`self_collision_xpbd` benchmark."""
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
def _fold_sheet(pos, n, folds, spacing, gap, warp, kk):
    """In place: an n-by-n sheet accordion-folded into `folds` layers."""
    w = n / folds
    for p in prange(n * n):
        i = p // n
        j = p % n
        u = i * spacing
        v = j * spacing
        layer = math.floor(j / w)
        t = j - layer * w
        if int(layer) % 2 == 1:          # every other run doubles back
            t = w - 1.0 - t
        x = u
        y = t * spacing
        z = layer * gap
        pos[0, p] = x + warp * math.sin(kk * (u + v))
        pos[1, p] = y + warp * math.sin(kk * (u - v))
        pos[2, p] = z + warp * math.sin(kk * u) * math.cos(kk * v)


def params():
    """The cloth thickness, the contact stiffness, the timestep, the iteration
    count and the relaxation."""
    dt = math.sqrt(_IMPLICIT / _STIFF)
    return _THICK, _STIFF, dt, _NUM_ITERS, _RELAX


def build_system(seed=0):
    """Build the benchmark's folded cloth."""
    n = _LAT
    total = n * n
    rng = np.random.default_rng(seed)
    kk = 2.0 * math.pi * _PERIODS / (n * _SPACING)

    pos = np.empty((3, total), dtype=np.float64)
    _fold_sheet(pos, n, _FOLDS, _SPACING, _GAP, _WARP, kk)
    pos += _JITTER * _SPACING * (2.0 * rng.random((3, total)) - 1.0)

    pos = np.ascontiguousarray(pos[:, rng.permutation(total)])
    return np.ascontiguousarray(pos.astype(np.float32))


_LAT = 1024        # sites per axis of the sheet
_SPACING = 1.0     # spacing of the sheet; the length unit of the test
_FOLDS = 8         # layers the sheet is folded into
_GAP = 0.70        # separation between neighbouring layers, in spacings
_WARP = 0.35       # amplitude of the smooth warp applied to the fold
_PERIODS = 3       # periods of that warp across the sheet
_JITTER = 0.02     # per-particle jitter, to break the fold's symmetry
_THICK = 0.98      # cloth thickness: the separation the solve enforces, and
_STIFF = 400.0     # contact stiffness
_IMPLICIT = 10.0   # dt^2 * stiff, so the compliance is its reciprocal
_NUM_ITERS = 8     # solve iterations; part of the answer, not a stopping rule
_RELAX = 0.9       # under-relaxation applied to each averaged correction
_SEED = 0


def _inputs():
    """Build the benchmark's cloth."""
    return build_system(seed=_SEED)


_WARMUP = 3
_ITERS = 5


def _fastest_ms(prepare):
    """Fastest exec() time over the timed calls, after the discarded ones."""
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
    thickness, stiff, dt, num_iters, relax = params()

    def prepare():
        solver = module.SelfCollisionXpbd()
        solver.input(par_p, thickness=thickness, stiff=stiff, dt=dt,
                     num_iters=num_iters, relax=relax)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    solver.output(o_p)
    return ms, o_p
