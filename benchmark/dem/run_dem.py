"""Inputs and single-module driver for the pybind11 + CUDA `dem` benchmark."""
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


@njit(cache=True, fastmath=False)
def _rand01(k):
    """splitmix64, as a deterministic per-index uniform on [0, 1)."""
    x = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(40)) / 16777216.0


@njit(cache=True, parallel=True, fastmath=False)
def _fill_pack(pos, vel, ang, rad, nx, ny, nz, spacing, jitter,
               r_lo, r_hi, shear, vrand, wrand, seed):
    """Positions, velocities, spins and radii of the pack, in lattice order."""
    for c in prange(nx * ny * nz):
        i = c // (ny * nz)
        j = (c // nz) % ny
        k = c % nz
        b = (seed * 7 + c) * 9973 + 1
        x = i * spacing + jitter * (2.0 * _rand01(b) - 1.0)
        y = j * spacing + jitter * (2.0 * _rand01(b + 1) - 1.0)
        z = k * spacing + jitter * (2.0 * _rand01(b + 2) - 1.0)
        pos[0, c] = x
        pos[1, c] = y
        pos[2, c] = z
        rad[c] = r_lo + (r_hi - r_lo) * _rand01(b + 3)
        vel[0, c] = shear * (y - 0.5 * ny * spacing) + vrand * (2.0 * _rand01(b + 4) - 1.0)
        vel[1, c] = vrand * (2.0 * _rand01(b + 5) - 1.0)
        vel[2, c] = vrand * (2.0 * _rand01(b + 6) - 1.0)
        ang[0, c] = wrand * (2.0 * _rand01(b + 7) - 1.0)
        ang[1, c] = wrand * (2.0 * _rand01(b + 8) - 1.0)
        ang[2, c] = wrand * (2.0 * _rand01(b + 9) - 1.0)


def init_pack(seed=0):
    """Build the benchmark's grain pack."""
    nx, ny, nz = _LAT
    n = nx * ny * nz
    pos = np.empty((3, n)); vel = np.empty((3, n))
    ang = np.empty((3, n)); rad = np.empty(n)
    _fill_pack(pos, vel, ang, rad, nx, ny, nz, _SPACING, _JITTER,
               _R_LO, _R_HI, _SHEAR, _VRAND, _WRAND, seed)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return (np.ascontiguousarray(pos[:, perm], dtype=np.float32),
            np.ascontiguousarray(vel[:, perm], dtype=np.float32),
            np.ascontiguousarray(ang[:, perm], dtype=np.float32),
            np.ascontiguousarray(rad[perm], dtype=np.float32))


_LAT = (144, 128, 112)   # 2,064,384 grains
_SPACING = 1.0
_JITTER = 0.12
_R_LO = 0.50
_R_HI = 0.60
_SHEAR = 0.01
_VRAND = 0.5
_WRAND = 0.6

_DENSITY = 2650.0        # quartz, so a grain of mean radius weighs about 1.8e3
_GRAVITY = 9.81
_K_N = 3.0e4
_GAMMA_N = 3.5e3
_GAMMA_T = 2.0e3
_MU = 0.4
_DT = 1.0e-2
_SEED = 0


def params():
    """The contact law, the material and the timestep."""
    return _K_N, _GAMMA_N, _GAMMA_T, _MU, _DENSITY, _GRAVITY, _DT


def _inputs():
    """Build the benchmark's grain pack."""
    return init_pack(seed=_SEED)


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

    Returns (ms, (o_p, o_v, o_w)) -- GPU time in milliseconds and the position,
    velocity and angular velocity after the step. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_v, par_w, par_r = _inputs()
    k_n, gamma_n, gamma_t, mu, density, gravity, dt = params()

    def prepare():
        solver = module.Dem()
        solver.input(par_p, par_v, par_w, par_r, k_n=k_n, gamma_n=gamma_n,
                     gamma_t=gamma_t, mu=mu, density=density, gravity=gravity, dt=dt)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    o_v = np.empty_like(par_v)
    o_w = np.empty_like(par_w)
    solver.output(o_p, o_v, o_w)
    return ms, (o_p, o_v, o_w)
