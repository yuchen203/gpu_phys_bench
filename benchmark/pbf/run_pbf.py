"""Inputs and single-module driver for the pybind11 + CUDA `pbf` benchmark."""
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


def _lattice_sums():
    """The rest packing's weight sum and squared-gradient sum, summed exactly
    over the lattice sites inside the kernel radius."""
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
                r2 = (d0 * d0) * (i * i + j * j + k * k)
                if r2 > h * h:
                    continue
                rho0 += w0 * (h * h - r2) ** 3
                if r2 > 0.0:
                    grad2 += (g0 * (h - math.sqrt(r2)) ** 2) ** 2
    return rho0, grad2


def params():
    """Every scalar the step takes, as a dict keyed by the argument names."""
    d0 = _FILL / _LAT
    h = _H_OVER_D * d0
    rho0, grad2 = _lattice_sums()

    vel_rms = _AMP * math.sqrt(3.0 * (1.0 + _NOISE * _NOISE))
    dt = _CFL * d0 / vel_rms
    k_abc = 2.0 * math.pi / (_VEL_CELLS * d0)

    return dict(
        h=h,
        rho0=rho0,
        eps=_EPS_REL * grad2 / (rho0 * rho0),
        corr_k=_CORR_K,
        corr_dq=_CORR_DQ_OVER_H * h,
        corr_n=_CORR_N,
        num_iters=_NUM_ITERS,
        dom_len=_DOM_LEN,
        dt=dt,
        gravity=_GRAV_FRAC * vel_rms / dt,
        vort_eps=_KICK * vel_rms / (dt * rho0 * k_abc * vel_rms),
        visc_c=_BLEND / rho0,
    )


def init_particles(seed=0):
    """Build the benchmark's particle positions and velocities."""
    d0 = _FILL / _LAT
    origin = 0.5 * (_DOM_LEN - _FILL)
    n = _LAT
    total = n * n * n

    pos = np.empty((3, total), dtype=np.float64)
    _fill_lattice(pos, n, d0, origin)

    wl = _DENS_CELLS * d0
    pos[1] += _WAVE * np.sin(2.0 * math.pi * (pos[1] - origin) / wl) * wl / (2.0 * math.pi)

    rng = np.random.default_rng(seed)
    pos += _JITTER * d0 * (2.0 * rng.random((3, total)) - 1.0)
    np.clip(pos, 0.0, _DOM_LEN, out=pos)

    k = 2.0 * math.pi / (_VEL_CELLS * d0)
    kx = k * (pos[0] - origin)
    ky = k * (pos[1] - origin)
    kz = k * (pos[2] - origin)
    vel = np.empty_like(pos)
    vel[0] = _AMP * (np.sin(kz) + np.cos(ky))
    vel[1] = _AMP * (np.sin(kx) + np.cos(kz))
    vel[2] = _AMP * (np.sin(ky) + np.cos(kx))
    vel += _NOISE * _AMP * rng.standard_normal((3, total))

    order = rng.permutation(total)
    return (np.ascontiguousarray(pos[:, order].astype(np.float32)),
            np.ascontiguousarray(vel[:, order].astype(np.float32)))


_DOM_LEN = 100.0    # the domain is the cube [0, _DOM_LEN]^3
_FILL = 80.0        # edge of the fluid block, centred in the domain
_LAT = 160          # lattice sites per axis, so _LAT^3 particles
_H_OVER_D = 2.0     # kernel radius in lattice spacings (~33 neighbours)
_JITTER = 0.15      # lattice-spacing jitter, to break the lattice's symmetry

_WAVE = 0.15        # amplitude of the density modulation along y
_DENS_CELLS = 16    # its wavelength, in lattice spacings
_AMP = 1.0          # velocity amplitude of the ABC field
_VEL_CELLS = 8      # its wavelength, in lattice spacings
_NOISE = 0.15       # per-particle velocity noise, as a fraction of _AMP

_EPS_REL = 1.0      # relaxation, relative to the rest packing's squared gradient
_NUM_ITERS = 5      # solver iterations, the usual number for PBF
_CORR_K = 0.1       # artificial pressure, at the published values
_CORR_DQ_OVER_H = 0.2
_CORR_N = 4
_CFL = 0.2          # prediction displacement, in particle spacings
_GRAV_FRAC = 0.15   # dt * gravity, as a fraction of the rms speed
_KICK = 0.06
_BLEND = 0.2        # fraction of the way each velocity moves to its local mean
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

    Returns (ms, (o_p, o_v)) -- GPU time in milliseconds and the particle
    positions and velocities after the step. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_v = _inputs()

    def prepare():
        solver = module.Pbf()
        solver.input(par_p, par_v, **params())
        return solver

    ms, solver = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    o_v = np.empty_like(par_v)
    solver.output(o_p, o_v)
    return ms, (o_p, o_v)
