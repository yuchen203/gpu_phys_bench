"""Inputs and single-module driver for the pybind11 + CUDA `mass_spring_pd`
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


_OFFSETS = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1),
                     (1, 1, 0), (1, -1, 0), (1, 0, 1),
                     (1, 0, -1), (0, 1, 1), (0, 1, -1)], dtype=np.int64)


@njit(cache=True, parallel=True, fastmath=False)
def _fill_lattice(pos, n, d0):
    """In place: a cubic lattice of n^3 sites at spacing d0, z fastest."""
    c = 0.5 * (n - 1) * d0
    for p in prange(n * n * n):
        i = p // (n * n)
        j = (p // n) % n
        k = p % n
        pos[0, p] = i * d0 - c
        pos[1, p] = j * d0 - c
        pos[2, p] = k * d0 - c


@njit(cache=True, parallel=True, fastmath=False)
def _deform_and_move(pos, vel, amp, kk, vel_amp):
    """Displace the lattice and give it a velocity field, both in place."""
    for p in prange(pos.shape[1]):
        x = pos[0, p]
        y = pos[1, p]
        z = pos[2, p]
        pos[0, p] = x + amp * math.sin(kk * (x + y))
        pos[1, p] = y + amp * math.sin(kk * (y + z))
        pos[2, p] = z + amp * math.sin(kk * (z + x))
        vel[0, p] = vel_amp * (math.sin(kk * z) + math.cos(kk * y))
        vel[1, p] = vel_amp * (math.sin(kk * x) + math.cos(kk * z))
        vel[2, p] = vel_amp * (math.sin(kk * y) + math.cos(kk * x))


def _build_springs(n):
    """Every spring of the lattice as (a, b, rest), grouped by offset;
    build_system's shuffle removes that grouping."""
    d0 = _SPACING
    idx = np.arange(n * n * n, dtype=np.int64).reshape(n, n, n)
    A, B, R = [], [], []
    for dx, dy, dz in _OFFSETS:
        def lo(d):
            return max(0, -d)

        def hi(d):
            return n - max(0, d)
        sa = idx[lo(dx):hi(dx), lo(dy):hi(dy), lo(dz):hi(dz)]
        sb = idx[lo(dx) + dx:hi(dx) + dx, lo(dy) + dy:hi(dy) + dy,
                 lo(dz) + dz:hi(dz) + dz]
        A.append(sa.ravel())
        B.append(sb.ravel())
        R.append(np.full(sa.size, d0 * math.sqrt(dx * dx + dy * dy + dz * dz)))
    return np.concatenate(A), np.concatenate(B), np.concatenate(R)


def params():
    """The stiffness, the timestep, the iteration count and the acceleration."""
    dt = math.sqrt(_IMPLICIT / _STIFF)
    max_deg = 2 * len(_OFFSETS)          # an interior lattice site's spring count
    off = _STIFF * max_deg
    rho = off / (1.0 / (dt * dt) + off)
    return _STIFF, dt, _NUM_ITERS, rho, _RELAX, _CHEB_START


def build_system(seed=0):
    """Build the benchmark's particles and springs, deterministic in `seed`."""
    n = _LAT
    nlat = n * n * n
    total = nlat + _FREE
    d0 = _SPACING
    kk = 2.0 * math.pi * _PERIODS / (n * d0)
    rng = np.random.default_rng(seed)

    pos = np.empty((3, total), dtype=np.float64)
    vel = np.empty((3, total), dtype=np.float64)
    _fill_lattice(pos, n, d0)
    half = 0.5 * (n - 1) * d0
    pos[:, nlat:] = (2.0 * rng.random((3, _FREE)) - 1.0) * half
    _deform_and_move(pos, vel, _STRAIN / kk, kk, _VEL)

    pos += _JITTER * d0 * (2.0 * rng.random((3, total)) - 1.0)
    vel += _NOISE * _VEL * rng.standard_normal((3, total))

    a, b, rest = _build_springs(n)

    perm = rng.permutation(total)
    where = np.empty(total, dtype=np.int64)
    where[perm] = np.arange(total)          # where[old] = new index
    pos = np.ascontiguousarray(pos[:, perm])
    vel = np.ascontiguousarray(vel[:, perm])
    a = where[a]
    b = where[b]

    sperm = rng.permutation(a.size)
    spring = np.ascontiguousarray(
        np.stack([a[sperm], b[sperm]]).astype(np.int32))
    rest_len = np.ascontiguousarray(rest[sperm].astype(np.float32))
    return (np.ascontiguousarray(pos.astype(np.float32)),
            np.ascontiguousarray(vel.astype(np.float32)), spring, rest_len)


_LAT = 96          # lattice sites per axis
_FREE = 4096       # particles belonging to no spring, scattered among the rest
_SPACING = 1.0     # rest spacing of the lattice; the length unit of the test
_PERIODS = 4       # periods of the deformation and velocity fields across the box
_STRAIN = 0.005    # peak strain the smooth deformation imposes on the springs
_JITTER = 0.005    # per-particle jitter, to break the lattice's symmetry
_VEL = 1.0         # velocity amplitude
_NOISE = 0.1       # per-particle velocity noise, as a fraction of _VEL
_STIFF = 400.0     # stiffness per unit mass
_IMPLICIT = 10.0   # dt^2 * stiff -- see the note on params()
_NUM_ITERS = 30    # local/global iterations; part of the answer, not a stopping rule
_RELAX = 0.9       # under-relaxation applied to each Jacobi sweep
_CHEB_START = 5    # iteration at which the Chebyshev weighting switches on
_SEED = 0


def _inputs():
    """Build the benchmark's particles and springs."""
    return build_system(seed=_SEED)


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

    Drives it with the benchmark's particles, springs and parameters under the
    timing protocol of _fastest_ms. Returns (ms, (o_x, o_v)) -- GPU
    time in milliseconds and the particle state after the step."""
    module = _load_ext(folder, name)
    par_x, par_v, spring, rest_len = _inputs()
    stiff, dt, num_iters, rho, relax, cheb_start = params()

    def prepare():
        solver = module.MassSpringPd()
        solver.input(par_x, par_v, spring, rest_len, stiff=stiff, dt=dt,
                     num_iters=num_iters, rho=rho, relax=relax, cheb_start=cheb_start)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_x = np.empty_like(par_x)
    o_v = np.empty_like(par_v)
    solver.output(o_x, o_v)
    return ms, (o_x, o_v)
