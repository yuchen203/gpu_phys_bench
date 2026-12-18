"""Inputs and single-module driver for the pybind11 + CUDA `lbm_d3q27`
benchmark."""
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


_C = np.array([[0, 0, 0],
               [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
               [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
               [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
               [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1],
               [1, 1, 1], [-1, -1, -1], [1, 1, -1], [-1, -1, 1],
               [1, -1, 1], [-1, 1, -1], [-1, 1, 1], [1, -1, -1]], dtype=np.float64)
_W = np.array([8.0 / 27.0] + [2.0 / 27.0] * 6 + [1.0 / 54.0] * 12
              + [1.0 / 216.0] * 8)


@njit(cache=True, fastmath=False)
def _rand01(k):
    """A deterministic hash of k into [0, 1)."""
    x = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(40)) / 16777216.0


@njit(cache=True, parallel=True, fastmath=False)
def _fill_macro(rho, ux, uy, uz, rx, ry, rz, mach, rho_amp, kx, ky, kz):
    """The macroscopic state, one value per cell, cells in (x, y, z) order with
    z fastest -- which is the C-contiguous layout of the shape the task
    specifies, so the reshape at the end of init_distributions moves nothing."""
    for c in prange(rx * ry * rz):
        i = c // (ry * rz)
        j = (c // rz) % ry
        m = c % rz
        x = kx * i
        y = ky * j
        z = kz * m
        ux[c] = mach * (math.sin(z) + math.cos(y))
        uy[c] = mach * (math.sin(x) + math.cos(z))
        uz[c] = mach * (math.sin(y) + math.cos(x))
        rho[c] = 1.0 + rho_amp * math.sin(x) * math.cos(y) * math.sin(z)


@njit(cache=True, fastmath=False)
def _feq(w, cx, cy, cz, r, vx, vy, vz):
    cu = cx * vx + cy * vy + cz * vz
    return w * r * (1.0 + 3.0 * cu + 4.5 * cu * cu
                    - 1.5 * (vx * vx + vy * vy + vz * vz))


@njit(cache=True, parallel=True, fastmath=False)
def _fill_defect(dr, dmx, dmy, dmz, rho, ux, uy, uz, C, W, neq, seed, ncells):
    """The raw perturbation's mass and momentum, per cell."""
    for c in prange(ncells):
        r = rho[c]; vx = ux[c]; vy = uy[c]; vz = uz[c]
        sr = 0.0; sx = 0.0; sy = 0.0; sz = 0.0
        for i in range(27):
            base = (seed * 27 + i + 1) * (ncells + 1)
            pert = _feq(W[i], C[i, 0], C[i, 1], C[i, 2], r, vx, vy, vz) \
                * neq * (2.0 * _rand01(base + c) - 1.0)
            sr += pert
            sx += C[i, 0] * pert
            sy += C[i, 1] * pert
            sz += C[i, 2] * pert
        dr[c] = sr; dmx[c] = sx; dmy[c] = sy; dmz[c] = sz


@njit(cache=True, parallel=True, fastmath=False)
def _fill_row(row, rho, ux, uy, uz, dr, dmx, dmy, dmz,
              cx, cy, cz, w, neq, base):
    """One direction's row: its equilibrium plus a perturbation that carries
    no mass and no momentum."""
    for c in prange(row.shape[0]):
        vx = ux[c]; vy = uy[c]; vz = uz[c]
        fe = _feq(w, cx, cy, cz, rho[c], vx, vy, vz)
        pert = fe * neq * (2.0 * _rand01(base + c) - 1.0)
        row[c] = fe + pert - w * (dr[c] + 3.0 * (cx * dmx[c] + cy * dmy[c]
                                                 + cz * dmz[c]))


def params():
    """The two relaxation rates."""
    tau_plus = 1.0 / _OMEGA_PLUS - 0.5
    return _OMEGA_PLUS, 1.0 / (_MAGIC / tau_plus + 0.5)


def init_distributions(seed=0):
    """Build the benchmark's distribution functions."""
    rx, ry, rz = _RES
    ncells = rx * ry * rz
    kx = 2.0 * math.pi * _PERIODS / rx
    ky = 2.0 * math.pi * _PERIODS / ry
    kz = 2.0 * math.pi * _PERIODS / rz

    rho = np.empty(ncells)
    ux = np.empty(ncells)
    uy = np.empty(ncells)
    uz = np.empty(ncells)
    _fill_macro(rho, ux, uy, uz, rx, ry, rz, _MACH, _RHO_AMP, kx, ky, kz)

    dr = np.empty(ncells)
    dmx = np.empty(ncells)
    dmy = np.empty(ncells)
    dmz = np.empty(ncells)
    _fill_defect(dr, dmx, dmy, dmz, rho, ux, uy, uz, _C, _W, _NEQ, seed, ncells)

    f = np.empty((27, ncells), dtype=np.float32)
    for i in range(27):
        base = (seed * 27 + i + 1) * (ncells + 1)
        _fill_row(f[i], rho, ux, uy, uz, dr, dmx, dmy, dmz,
                  _C[i, 0], _C[i, 1], _C[i, 2], _W[i], _NEQ, base)
    return f.reshape(27, rx, ry, rz)


_RES = (288, 256, 224)  # res_x, res_y, res_z: 16.5M cells, 1.66 GB of data
_PERIODS = 4       # periods of the macroscopic fields across each axis
_MACH = 0.05
_RHO_AMP = 0.05    # density variation about one
_NEQ = 0.18
_OMEGA_PLUS = 1.8  # the viscous rate
_MAGIC = 0.25      # Lambda, which fixes omega_minus
_SEED = 0


def _inputs():
    """Build the benchmark's distribution functions."""
    return init_distributions(seed=_SEED)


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

    Returns (ms, o_f) -- GPU time in milliseconds and the distributions after
    the full step. Prints nothing."""
    module = _load_ext(folder, name)
    par_f = _inputs()
    omega_plus, omega_minus = params()

    def prepare():
        solver = module.LbmD3Q27()
        solver.input(par_f, omega_plus=omega_plus, omega_minus=omega_minus)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_f = np.empty_like(par_f)
    solver.output(o_f)
    return ms, o_f
