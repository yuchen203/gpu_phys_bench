"""Inputs and single-module driver for the pybind11 + CUDA `fem_pd` benchmark."""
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


_SPLIT = np.array([[(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
                   [(0, 0, 0), (1, 0, 0), (1, 1, 1), (1, 0, 1)],
                   [(0, 0, 0), (0, 1, 0), (1, 1, 1), (1, 1, 0)],
                   [(0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)],
                   [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)],
                   [(0, 0, 0), (0, 0, 1), (1, 1, 1), (0, 1, 1)]], dtype=np.int64)


@njit(cache=True, parallel=True, fastmath=False)
def _fill_lattice(pos, n, h):
    """In place: the (n+1)^3 lattice vertices at spacing h, centred on the
    origin, k fastest. Centred because the strain is a difference of nearby
    positions, and coordinate range costs precision in it."""
    m = n + 1
    c = 0.5 * n * h
    for p in prange(m * m * m):
        i = p // (m * m)
        j = (p // m) % m
        k = p % m
        pos[0, p] = i * h - c
        pos[1, p] = j * h - c
        pos[2, p] = k * h - c


@njit(cache=True, parallel=True, fastmath=False)
def _deform_and_move(rest, pos, vel, amp, kk, vel_amp):
    """Displace the lattice into the deformed configuration and give it a
    velocity field. `rest` is read and left alone; `pos` and `vel` are written."""
    for p in prange(rest.shape[1]):
        x = rest[0, p]
        y = rest[1, p]
        z = rest[2, p]
        pos[0, p] = x + amp * math.sin(kk * (x + y))
        pos[1, p] = y + amp * math.sin(kk * (y + z))
        pos[2, p] = z + amp * math.sin(kk * (z + x))
        vel[0, p] = vel_amp * (math.sin(kk * z) + math.cos(kk * y))
        vel[1, p] = vel_amp * (math.sin(kk * x) + math.cos(kk * z))
        vel[2, p] = vel_amp * (math.sin(kk * y) + math.cos(kk * x))


def _build_tets(n):
    """The tetrahedron list of the whole block, as a (4, num_tets) int array."""
    m = n + 1
    idx = np.arange(m * m * m, dtype=np.int64).reshape(m, m, m)
    cells = [np.arange(n)] * 3
    I, J, K = np.meshgrid(*cells, indexing="ij")
    out = []
    for s in range(_SPLIT.shape[0]):
        corners = []
        for v in range(4):
            dx, dy, dz = _SPLIT[s, v]
            corners.append(idx[I + dx, J + dy, K + dz].ravel())
        out.append(np.stack(corners))
    return np.concatenate(out, axis=1)


def params():
    """The density, the stiffness, the timestep, the iteration count and the
    numbers that accelerate the sweep."""
    e, nu = _YOUNG, _POISSON
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    stiff = 2.0 * mu
    h = _EXTENT / _CELLS
    speed = math.sqrt((lam + 2.0 * mu) / _RHO)
    dt = _IMPLICIT * h / speed
    return _RHO, stiff, dt, _NUM_ITERS, _CHEB_RHO, _RELAX, _CHEB_START


def build_system(seed=0):
    """Build the benchmark's mesh."""
    n = _CELLS
    m = n + 1
    nv = m * m * m
    h = _EXTENT / n
    kk = 2.0 * math.pi * _PERIODS / _EXTENT
    rng = np.random.default_rng(seed)

    rest = np.empty((3, nv), dtype=np.float64)
    pos = np.empty((3, nv), dtype=np.float64)
    vel = np.empty((3, nv), dtype=np.float64)
    _fill_lattice(rest, n, h)
    _deform_and_move(rest, pos, vel, _STRAIN / kk, kk, _VEL)

    pos += _JITTER * h * (2.0 * rng.random((3, nv)) - 1.0)
    vel += _NOISE * _VEL * rng.standard_normal((3, nv))

    tet = _build_tets(n)

    perm = rng.permutation(nv)
    where = np.empty(nv, dtype=np.int64)
    where[perm] = np.arange(nv)          # where[old] = new index
    rest = np.ascontiguousarray(rest[:, perm])
    pos = np.ascontiguousarray(pos[:, perm])
    vel = np.ascontiguousarray(vel[:, perm])
    tet = where[tet]

    tperm = rng.permutation(tet.shape[1])
    tet = np.ascontiguousarray(tet[:, tperm].astype(np.int32))

    _assert_valid(rest, pos, tet, vel, params()[2])

    return (np.ascontiguousarray(pos.astype(np.float32)),
            np.ascontiguousarray(vel.astype(np.float32)),
            np.ascontiguousarray(rest.astype(np.float32)), tet)


def _assert_valid(rest, pos, tet, vel, dt):
    """Every rest element positively oriented, every deformed element
    uninverted, every vertex used by at least one element -- and the
    free-flight mesh uninverted too."""
    nt = tet.shape[1]
    worst = [np.inf, np.inf, np.inf]
    step = 2_000_000
    for a in range(0, nt, step):
        T = tet[:, a:a + step]

        def dets(p):
            q = p[:, T[0]]
            return np.linalg.det(np.stack([p[:, T[1]] - q,
                                           p[:, T[2]] - q,
                                           p[:, T[3]] - q], axis=2).transpose(1, 0, 2))
        worst[0] = min(worst[0], dets(rest).min())
        worst[1] = min(worst[1], dets(pos).min())
        worst[2] = min(worst[2], dets(pos + dt * vel).min())
    if worst[0] <= 0.0:
        raise RuntimeError("rest mesh has a non-positive element: min det %g" % worst[0])
    if worst[1] <= 0.0:
        raise RuntimeError("deformed mesh has an inverted element: min det %g" % worst[1])
    if worst[2] <= 0.0:
        raise RuntimeError(
            "the free-flight mesh y = x + dt v has an inverted element: min det "
            "%g. The first local step projects those elements, and an inverted "
            "one reaches the closest rotation through the sign-flip branch, "
            "where implementations may legitimately differ. Reduce _VEL or "
            "_IMPLICIT -- what bounds this is their product, not either alone."
            % worst[2])
    used = np.bincount(tet.reshape(-1).astype(np.int64), minlength=rest.shape[1])
    if used.min() == 0:
        raise RuntimeError("%d vertices belong to no element" % int((used == 0).sum()))


_CELLS = 64        # cells per axis: (_CELLS+1)^3 vertices, 6*_CELLS^3 elements.
_EXTENT = 1.0      # edge length of the block; the length unit of the test
_PERIODS = 2       # periods of the deformation and velocity fields across the block
_STRAIN = 0.08     # peak strain the smooth deformation imposes
_JITTER = 0.05     # per-vertex jitter, in element widths, to break the lattice's symmetry
_VEL = 8.0
_NOISE = 0.1       # per-vertex velocity noise, as a fraction of _VEL
_YOUNG = 1.0e6     # Young's modulus
_POISSON = 0.4     # Poisson ratio; well clear of 1/2, where lam would blow up
_RHO = 1.0e3       # density
_IMPLICIT = 2.0    # dt as a multiple of an element's dilatational wave
_NUM_ITERS = 8     # projective-dynamics iterations; part of the answer, not a budget
_RELAX = 0.9       # under-relaxation applied to each Jacobi sweep
_CHEB_START = 2    # iteration at which the Chebyshev weighting switches on
_CHEB_RHO = 0.8859 # the Jacobi spectral radius of A; see the note on params()
_SEED = 0


def _inputs():
    """Build the benchmark's mesh."""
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

    Drives it with the benchmark's mesh and parameters under the timing
    protocol above. Returns (ms, (o_x, o_v)) -- GPU
    time in milliseconds and the vertex state after the step."""
    module = _load_ext(folder, name)
    par_x, par_v, par_rest, tet = _inputs()
    rho, stiff, dt, num_iters, cheb_rho, relax, cheb_start = params()

    def prepare():
        solver = module.FemPd()
        solver.input(par_x, par_v, par_rest, tet, rho=rho, stiff=stiff, dt=dt,
                     num_iters=num_iters, cheb_rho=cheb_rho, relax=relax,
                     cheb_start=cheb_start)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_x = np.empty_like(par_x)
    o_v = np.empty_like(par_v)
    solver.output(o_x, o_v)
    return ms, (o_x, o_v)
