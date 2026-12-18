"""Inputs and single-module driver for the pybind11 + CUDA `viscosity_pbf`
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


def packing_density():
    """The sum of the weights over the undeformed lattice, summed exactly over
    the sites inside the kernel radius."""
    d0 = _FILL / _LAT
    h = _H_OVER_D * d0
    w0 = 315.0 / (64.0 * math.pi * h ** 9)
    reach = int(math.floor(_H_OVER_D)) + 1
    rho = 0.0
    for i in range(-reach, reach + 1):
        for j in range(-reach, reach + 1):
            for k in range(-reach, reach + 1):
                r2 = (d0 * d0) * (i * i + j * j + k * k)
                if r2 <= h * h:
                    rho += w0 * (h * h - r2) ** 3
    return rho


def params():
    """The kernel radius and the viscosity coefficient."""
    h = _H_OVER_D * (_FILL / _LAT)
    return h, _BLEND / packing_density()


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

    vel += _NOISE * _AMP * rng.standard_normal((3, total))

    order = rng.permutation(total)
    return (np.ascontiguousarray(pos[:, order].astype(np.float32)),
            np.ascontiguousarray(vel[:, order].astype(np.float32)))


_LAT = 160         # lattice sites per axis, so _LAT^3 particles
_FILL = 80.0       # edge of the fluid block
_ORIGIN = 10.0     # its corner, away from zero on purpose
_H_OVER_D = 2.0    # kernel radius in lattice spacings (~33 neighbours)
_JITTER = 0.15     # lattice-spacing jitter, to break the lattice's symmetry
_WAVE_CELLS = 8    # ABC wavelength, in lattice spacings
_AMP = 1.0         # velocity amplitude of the smooth field
_NOISE = 0.15      # per-particle noise, as a fraction of _AMP
_BLEND = 0.2       # fraction of the way each velocity moves to its local mean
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
    h, visc_c = params()

    def prepare():
        solver = module.ViscosityPbf()
        solver.input(par_p, par_v, h=h, visc_c=visc_c)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_v = np.empty_like(par_v)
    solver.output(o_v)
    return ms, o_v
