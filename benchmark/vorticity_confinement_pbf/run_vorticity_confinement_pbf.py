"""Inputs and single-module driver for the pybind11 + CUDA
`vorticity_confinement_pbf` benchmark."""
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
    """The kernel radius, the confinement strength and the timestep."""
    d0 = _FILL / _LAT
    h = _H_OVER_D * d0
    k = 2.0 * math.pi / (_WAVE_CELLS * d0)

    w0 = 315.0 / (64.0 * math.pi * h ** 9)
    reach = int(math.floor(_H_OVER_D)) + 1
    rho = 0.0
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            for kk in range(-reach, reach + 1):
                r2 = (d0 * d0) * (i * i + j * j + kk * kk)
                if r2 <= h * h:
                    rho += w0 * (h * h - r2) ** 3

    vel_rms = math.sqrt(3.0) * _AMP
    curl_rms = k * vel_rms
    vort_eps = _KICK * vel_rms / (_DT * rho * curl_rms)
    return h, vort_eps, _DT


def init_particles(seed=0):
    """Build the benchmark's particle positions and velocities."""
    d0 = _FILL / _LAT
    n = _LAT
    total = n * n * n

    pos = np.empty((3, total), dtype=np.float64)
    _fill_lattice(pos, n, d0, _ORIGIN)

    rng = np.random.default_rng(seed)
    pos += _JITTER * d0 * (2.0 * rng.random((3, total)) - 1.0)

    k = 2.0 * math.pi / (_WAVE_CELLS * d0)
    kx = k * (pos[0] - _ORIGIN)
    ky = k * (pos[1] - _ORIGIN)
    kz = k * (pos[2] - _ORIGIN)
    vel = np.empty_like(pos)
    vel[0] = _AMP * (np.sin(kz) + np.cos(ky))
    vel[1] = _AMP * (np.sin(kx) + np.cos(kz))
    vel[2] = _AMP * (np.sin(ky) + np.cos(kx))

    order = rng.permutation(total)
    return (np.ascontiguousarray(pos[:, order].astype(np.float32)),
            np.ascontiguousarray(vel[:, order].astype(np.float32)))


def curl_exact(par_p):
    """The analytic curl of the velocity field at the given positions."""
    d0 = _FILL / _LAT
    k = 2.0 * math.pi / (_WAVE_CELLS * d0)
    p = par_p.astype(np.float64)
    kx = k * (p[0] - _ORIGIN)
    ky = k * (p[1] - _ORIGIN)
    kz = k * (p[2] - _ORIGIN)
    w = np.empty_like(p)
    w[0] = k * _AMP * (np.sin(kz) + np.cos(ky))
    w[1] = k * _AMP * (np.sin(kx) + np.cos(kz))
    w[2] = k * _AMP * (np.sin(ky) + np.cos(kx))
    return w


_LAT = 160         # lattice sites per axis, so _LAT^3 particles
_FILL = 80.0       # edge of the fluid block
_ORIGIN = 10.0     # its corner, away from zero on purpose
_H_OVER_D = 2.0    # kernel radius in lattice spacings (~33 neighbours)
_JITTER = 0.15     # lattice-spacing jitter, to break the lattice's symmetry
_WAVE_CELLS = 16   # ABC wavelength, in lattice spacings
_AMP = 1.0         # velocity amplitude of the field
_KICK = 0.02       # target velocity change, as a fraction of the rms speed
_DT = 0.01
_SEED = 0


def _inputs():
    """Build the benchmark's particle positions and velocities."""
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

    Returns (ms, o_v) -- GPU time in milliseconds and the particle velocities
    after the step. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_v = _inputs()
    h, vort_eps, dt = params()

    def prepare():
        solver = module.VorticityConfinementPbf()
        solver.input(par_p, par_v, h=h, vort_eps=vort_eps, dt=dt)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_v = np.empty_like(par_v)
    solver.output(o_v)
    return ms, o_v
