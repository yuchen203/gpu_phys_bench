"""Inputs and single-module driver for the pybind11 + CUDA
`solve_constraint_xpbd` benchmark."""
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


_OFFSETS = np.array([(1, 0), (0, 1),          # structural
                     (1, 1), (1, -1),         # shear
                     (2, 0), (0, 2)],         # bend
                    dtype=np.int64)


@njit(cache=True, parallel=True, fastmath=False)
def _roll_sheet(pos, n, spacing, gap, r0):
    """In place: the sheet rolled up, like a rolled towel, j fastest."""
    b = gap / (2.0 * math.pi)
    for p in prange(n * n):
        i = p // n
        j = p % n
        s = j * spacing
        th = (-r0 + math.sqrt(r0 * r0 + 2.0 * b * s)) / b
        r = r0 + b * th
        pos[0, p] = i * spacing - 0.5 * (n - 1) * spacing
        pos[1, p] = r * math.cos(th)
        pos[2, p] = r * math.sin(th)


@njit(cache=True, parallel=True, fastmath=False)
def _deform_and_move(pos, vel, amp, kk, vel_amp, n, spacing):
    """Strain the rolled cloth and give it a velocity field, both in place."""
    for p in prange(pos.shape[1]):
        i = float(p // n) * spacing
        j = float(p % n) * spacing
        pos[0, p] += amp * math.sin(kk * (i + j))
        pos[1, p] += amp * math.sin(kk * (i - j))
        pos[2, p] += amp * math.sin(kk * i)
        vel[0, p] = vel_amp * (math.sin(kk * j) + math.cos(kk * i))
        vel[1, p] = vel_amp * (math.sin(kk * i) + math.cos(kk * j))
        vel[2, p] = vel_amp * math.sin(kk * (i + j))


def _build_springs(n):
    """Every spring of the sheet, as index pairs and rest lengths."""
    d0 = _SPACING
    idx = np.arange(n * n, dtype=np.int64).reshape(n, n)
    A, B, R = [], [], []
    for dx, dy in _OFFSETS:
        def lo(d):
            return max(0, -d)

        def hi(d):
            return n - max(0, d)
        sa = idx[lo(dx):hi(dx), lo(dy):hi(dy)]
        sb = idx[lo(dx) + dx:hi(dx) + dx, lo(dy) + dy:hi(dy) + dy]
        A.append(sa.ravel())
        B.append(sb.ravel())
        R.append(np.full(sa.size, d0 * math.sqrt(dx * dx + dy * dy)))
    return np.concatenate(A), np.concatenate(B), np.concatenate(R)


def params():
    """The stiffness, the timestep, the iteration count and the relaxation."""
    dt = math.sqrt(_IMPLICIT / _STIFF)
    return _STIFF, dt, _NUM_ITERS, _RELAX


def build_system(seed=0):
    """Build the benchmark's particles and springs."""
    n = _LAT
    nlat = n * n
    total = nlat + _FREE
    d0 = _SPACING
    kk = 2.0 * math.pi * _PERIODS / (n * d0)
    rng = np.random.default_rng(seed)

    pos = np.empty((3, total), dtype=np.float64)
    vel = np.empty((3, total), dtype=np.float64)
    _roll_sheet(pos, n, d0, _GAP, _R0)
    rmax = math.sqrt((pos[1, :nlat] ** 2 + pos[2, :nlat] ** 2).max())
    ang = rng.random(_FREE) * 2.0 * math.pi
    rad = rmax + 2.0 + rng.random(_FREE) * 6.0
    pos[0, nlat:] = (rng.random(_FREE) - 0.5) * (n - 1) * d0
    pos[1, nlat:] = rad * np.cos(ang)
    pos[2, nlat:] = rad * np.sin(ang)
    _deform_and_move(pos, vel, _STRAIN / kk, kk, _VEL, n, d0)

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


_LAT = 1024        # sites per axis of the sheet
_FREE = 4096       # particles belonging to no spring, scattered among the rest
_SPACING = 1.0     # rest spacing of the lattice; the length unit of the test
_PERIODS = 4       # periods of the deformation and velocity fields across the box
_STRAIN = 0.005    # peak in-plane strain the smooth deformation imposes
_GAP = 0.45        # separation between neighbouring turns of the roll, in
_R0 = 5.0          # radius the roll starts at
_THICK = 0.98      # unused: nothing here reads it, and no thickness is an
_JITTER = 0.005    # per-particle jitter, to break the lattice's symmetry
_VEL = 1.0         # velocity amplitude
_NOISE = 0.1       # per-particle velocity noise, as a fraction of _VEL
_STIFF = 400.0     # stiffness per unit mass
_IMPLICIT = 10.0   # dt^2 * stiff
_NUM_ITERS = 8     # constraint iterations; part of the answer, not a stopping rule
_RELAX = 0.9       # under-relaxation applied to each averaged correction
_SEED = 0


def _inputs():
    """Build the cloth and hand back the state the solve starts from."""
    pos, vel, spring, rest_len = build_system(seed=_SEED)
    _, dt, _, _ = params()
    par_p = pos.astype(np.float64) + dt * vel.astype(np.float64)
    return (np.ascontiguousarray(par_p.astype(np.float32)), spring, rest_len)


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
    par_p, spring, rest_len = _inputs()
    stiff, dt, num_iters, relax = params()

    def prepare():
        solver = module.SolveConstraintXpbd()
        solver.input(par_p, spring, rest_len, stiff=stiff, dt=dt,
                     num_iters=num_iters, relax=relax)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_p = np.empty_like(par_p)
    solver.output(o_p)
    return ms, o_p
