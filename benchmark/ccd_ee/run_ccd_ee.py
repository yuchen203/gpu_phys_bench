"""Inputs and single-module driver for the pybind11 + CUDA `ccd_ee` benchmark."""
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
    """splitmix64, as a deterministic per-index uniform on [0, 1)."""
    x = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(40)) / 16777216.0


@njit(cache=True, parallel=True, fastmath=False)
def _stack(pos, end, n, layers, spacing, gap, offset, wave, waveper, phase,
           drive, driveper, swirl, swirlper, jitter, seed):
    """Start and proposed end positions of the stack, sheet slowest."""
    half = 0.5 * (layers - 1)
    kw = 2.0 * math.pi * waveper / (n * spacing)
    kd = 2.0 * math.pi * driveper / (n * spacing)
    for p in prange(layers * n * n):
        l = p // (n * n)
        q = p % (n * n)
        i = q // n
        j = q % n
        u = i * spacing + l * offset
        v = j * spacing + l * offset * 0.618
        ph = l * phase
        kl = kw * (1.0 + 0.3 * l)
        z = l * gap + wave * math.sin(kl * u + ph) * math.cos(kl * v + ph)
        pos[0, p] = u
        pos[1, p] = v
        pos[2, p] = z
        w = 0.5 * (1.0 + math.sin(kd * u) * math.cos(kd * v))
        dz = -drive * w * (l - half) / half
        sw = swirl * (l - half) / half
        ks = 2.0 * math.pi * swirlper / (n * spacing)
        rx = u + sw * math.sin(ks * v)
        ry = v + sw * math.sin(ks * u)
        b = (seed * 5 + p) * 7717 + 1
        end[0, p] = rx + jitter * (2.0 * _rand01(b) - 1.0)
        end[1, p] = ry + jitter * (2.0 * _rand01(b + 1) - 1.0)
        end[2, p] = z + dz + jitter * (2.0 * _rand01(b + 2) - 1.0)


@njit(cache=True, parallel=True, fastmath=False)
def _edges(edge, n, layers):
    """Every edge of the triangulated lattice, once: the lattice directions and
    the diagonal each cell is split along, laid out sheet by sheet."""
    nh = (n - 1) * n
    nv = n * (n - 1)
    nd = (n - 1) * (n - 1)
    per = nh + nv + nd
    for c in prange(layers * per):
        l = c // per
        q = c % per
        base = l * n * n
        e = l * per + q
        if q < nh:
            i = q // n
            j = q % n
            edge[0, e] = base + i * n + j
            edge[1, e] = base + (i + 1) * n + j
        elif q < nh + nv:
            r = q - nh
            i = r // (n - 1)
            j = r % (n - 1)
            edge[0, e] = base + i * n + j
            edge[1, e] = base + i * n + (j + 1)
        else:
            r = q - nh - nv
            i = r // (n - 1)
            j = r % (n - 1)
            edge[0, e] = base + (i + 1) * n + j
            edge[1, e] = base + i * n + (j + 1)


def init_cloth(seed=0):
    """Build the benchmark's mesh."""
    n, layers = _LAT, _LAYERS
    m = layers * n * n
    pos = np.empty((3, m))
    end = np.empty((3, m))
    _stack(pos, end, n, layers, _SPACING, _GAP, _OFFSET, _WAVE, _WAVEPER,
           _PHASE, _DRIVE, _DRIVEPER, _SWIRL, _SWIRLPER, _JITTER, seed)
    nedge = layers * ((n - 1) * n + n * (n - 1) + (n - 1) * (n - 1))
    edge = np.empty((2, nedge), dtype=np.int32)
    _edges(edge, n, layers)
    return (np.ascontiguousarray(pos, dtype=np.float32),
            np.ascontiguousarray(end, dtype=np.float32),
            np.ascontiguousarray(edge))


_LAT = 320
_LAYERS = 4
_SPACING = 1.0     # lattice spacing within a sheet; the length unit of the test
_GAP = 0.5         # separation between neighbouring sheets

_OFFSET = 0.37

_WAVE = 0.13       # waviness of each sheet, so the stack is not a flat lattice
_WAVEPER = 3.0
_PHASE = 1.1       # phase and wavenumber both vary from sheet to sheet, so the

_DRIVE = 1.6
_DRIVEPER = 2.0
_SWIRL = 0.0
_SWIRLPER = 24.0
_JITTER = 0.06     # per-vertex random displacement, which decides each pair
_SEED = 0


def _inputs():
    """Build the benchmark's mesh."""
    return init_cloth(seed=_SEED)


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
    """Run one compiled module from <folder>/<name>.so on the benchmark's
    mesh, under the timing protocol of _fastest_ms.

    Returns (ms, o_toi) -- GPU time in milliseconds and the per-edge earliest
    time of impact. Prints nothing."""
    module = _load_ext(folder, name)
    par_x, par_y, par_edge = _inputs()

    def prepare():
        solver = module.CcdEe()
        solver.input(par_x, par_y, par_edge)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_toi = np.empty(par_edge.shape[1], dtype=np.float32)
    solver.output(o_toi)
    return ms, o_toi
