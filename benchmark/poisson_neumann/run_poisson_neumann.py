"""Inputs and single-module driver for the pybind11 + CUDA `poisson_neumann`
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


@njit(cache=True, fastmath=False)
def _frac_neg(a, b):
    """Fraction of the segment between two nodes on which a field sampled at
    its ends is negative, the zero crossing placed by linear interpolation."""
    if a < 0.0 and b < 0.0:
        return 1.0
    if a < 0.0:
        return a / (a - b)
    if b < 0.0:
        return b / (b - a)
    return 0.0


@njit(cache=True, fastmath=False)
def _area_neg(p0, p1, p2, p3):
    """Fraction of a unit square on which a field sampled at its four corners
    is negative, the corners given in circular order."""
    n = ((1 if p0 < 0.0 else 0) + (1 if p1 < 0.0 else 0)
         + (1 if p2 < 0.0 else 0) + (1 if p3 < 0.0 else 0))
    if n == 4:
        return 1.0
    if n == 0:
        return 0.0

    if n == 3:
        for _ in range(4):          # rotate the one positive corner to the front
            if p0 >= 0.0:
                break
            p0, p1, p2, p3 = p1, p2, p3, p0
        return 1.0 - 0.5 * (1.0 - _frac_neg(p0, p3)) * (1.0 - _frac_neg(p0, p1))

    if n == 1:
        for _ in range(4):          # rotate the one negative corner to the front
            if p0 < 0.0:
                break
            p0, p1, p2, p3 = p1, p2, p3, p0
        return 0.5 * _frac_neg(p0, p3) * _frac_neg(p0, p1)

    for _ in range(4):
        if p0 < 0.0 and (p1 < 0.0 or p2 < 0.0):
            break
        p0, p1, p2, p3 = p1, p2, p3, p0
    if p1 < 0.0:
        return 0.5 * (_frac_neg(p0, p3) + _frac_neg(p1, p2))
    if 0.25 * (p0 + p1 + p2 + p3) < 0.0:
        return 1.0 - (0.5 * (1.0 - _frac_neg(p0, p3)) * (1.0 - _frac_neg(p2, p3))
                      + 0.5 * (1.0 - _frac_neg(p0, p1)) * (1.0 - _frac_neg(p2, p1)))
    return (0.5 * _frac_neg(p0, p1) * _frac_neg(p0, p3)
            + 0.5 * _frac_neg(p2, p1) * _frac_neg(p2, p3))


@njit(cache=True, fastmath=False)
def _area_open(p0, p1, p2, p3):
    """The open fraction of a face: the same area on the side phi is positive,
    which is the side the fluid is on."""
    return _area_neg(-p0, -p1, -p2, -p3)


@njit(cache=True, parallel=True, fastmath=False)
def _fill_phi(phi, off, cx, cy, radius):
    """Signed distance to the solid cylinder, positive in fluid, sampled at
    index + `off`, which is 0 for the grid nodes."""
    mx, my, mz = phi.shape
    for i in prange(mx):
        dx = i + off - cx
        for j in range(my):
            dy = j + off - cy
            d = math.sqrt(dx * dx + dy * dy) - radius
            for k in range(mz):
                phi[i, j, k] = d


@njit(cache=True, parallel=True, fastmath=False)
def _fill_lhs(a_diag, a_x, a_y, a_z, is_dof, phi):
    """The cut-cell coefficients, from the solid's distance field at the nodes."""
    nx, ny, nz = a_diag.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                a_diag[i, j, k] = 0.0
                a_x[i, j, k] = 0.0
                a_y[i, j, k] = 0.0
                a_z[i, j, k] = 0.0
                if not is_dof[i, j, k]:
                    continue

                d = 0.0
                if i < nx - 1 and is_dof[i + 1, j, k]:
                    f = _area_open(phi[i + 1, j, k], phi[i + 1, j + 1, k],
                                   phi[i + 1, j + 1, k + 1], phi[i + 1, j, k + 1])
                    a_x[i, j, k] = -f
                    d += f
                if i > 0 and is_dof[i - 1, j, k]:
                    d += _area_open(phi[i, j, k], phi[i, j + 1, k],
                                    phi[i, j + 1, k + 1], phi[i, j, k + 1])

                if j < ny - 1 and is_dof[i, j + 1, k]:
                    f = _area_open(phi[i, j + 1, k], phi[i + 1, j + 1, k],
                                   phi[i + 1, j + 1, k + 1], phi[i, j + 1, k + 1])
                    a_y[i, j, k] = -f
                    d += f
                if j > 0 and is_dof[i, j - 1, k]:
                    d += _area_open(phi[i, j, k], phi[i + 1, j, k],
                                    phi[i + 1, j, k + 1], phi[i, j, k + 1])

                if k < nz - 1 and is_dof[i, j, k + 1]:
                    f = _area_open(phi[i, j, k + 1], phi[i + 1, j, k + 1],
                                   phi[i + 1, j + 1, k + 1], phi[i, j + 1, k + 1])
                    a_z[i, j, k] = -f
                    d += f
                if k > 0 and is_dof[i, j, k - 1]:
                    d += _area_open(phi[i, j, k], phi[i + 1, j, k],
                                    phi[i + 1, j + 1, k], phi[i, j + 1, k])

                a_diag[i, j, k] = d


@njit(cache=True, parallel=True, fastmath=False)
def _apply_a(a_diag, a_x, a_y, a_z, is_dof, x, out):
    """out = A x over the active set, skipping couplings that leave the grid."""
    nx, ny, nz = x.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not is_dof[i, j, k]:
                    out[i, j, k] = 0.0
                    continue
                v = a_diag[i, j, k] * x[i, j, k]
                if i > 0:
                    v += a_x[i - 1, j, k] * x[i - 1, j, k]
                if i < nx - 1:
                    v += a_x[i, j, k] * x[i + 1, j, k]
                if j > 0:
                    v += a_y[i, j - 1, k] * x[i, j - 1, k]
                if j < ny - 1:
                    v += a_y[i, j, k] * x[i, j + 1, k]
                if k > 0:
                    v += a_z[i, j, k - 1] * x[i, j, k - 1]
                if k < nz - 1:
                    v += a_z[i, j, k] * x[i, j, k + 1]
                out[i, j, k] = v


def make_solid(res_x, res_y, res_z):
    """The solid's distance field at the grid nodes, positive in fluid."""
    cx, cy = 0.5 * res_x, 0.5 * res_y
    radius = _CYL_RADIUS * min(res_x, res_y)

    phi_node = np.empty((res_x + 1, res_y + 1, res_z + 1), dtype=np.float32)
    _fill_phi(phi_node, 0.0, cx, cy, radius)
    return phi_node


def make_is_dof(phi_node):
    """The active set: every cell holding any fluid at all, which is every cell
    with a corner outside the solid."""
    p = phi_node > 0.0
    return np.ascontiguousarray(
        p[:-1, :-1, :-1] | p[1:, :-1, :-1] | p[:-1, 1:, :-1] | p[:-1, :-1, 1:]
        | p[1:, 1:, :-1] | p[1:, :-1, 1:] | p[:-1, 1:, 1:] | p[1:, 1:, 1:])


def make_x_ref(res_x, res_y, res_z, is_dof, seed=0):
    """The field b is manufactured from: a ramp over the flattened index plus
    uniform noise, zeroed outside the active set and shifted to zero mean over
    the active set. Deterministic in `seed`."""
    shape = (res_x, res_y, res_z)
    n = res_x * res_y * res_z
    rng = np.random.default_rng(seed)
    ramp = np.arange(n, dtype=np.float32).reshape(shape) / np.float32(n)
    noise = rng.uniform(-1.0, 0.0, size=shape).astype(np.float32)
    x_ref = np.where(is_dof, ramp + noise, 0.0).astype(np.float64)
    x_ref[is_dof] -= x_ref[is_dof].mean()
    return np.where(is_dof, x_ref, 0.0).astype(np.float32)


def init_poisson_system(res_x, res_y, res_z, seed=0):
    """Build the benchmark's linear system A x = b over the active set."""
    shape = (res_x, res_y, res_z)
    phi_node = make_solid(res_x, res_y, res_z)
    is_dof = make_is_dof(phi_node)

    a_diag = np.empty(shape, dtype=np.float32)
    a_x = np.empty(shape, dtype=np.float32)
    a_y = np.empty(shape, dtype=np.float32)
    a_z = np.empty(shape, dtype=np.float32)
    while True:
        _fill_lhs(a_diag, a_x, a_y, a_z, is_dof, phi_node)
        empty = is_dof & (a_diag <= 0.0)
        if not empty.any():
            break
        is_dof = np.ascontiguousarray(is_dof & ~empty)

    x_ref = make_x_ref(res_x, res_y, res_z, is_dof, seed)

    b = np.empty(shape, dtype=np.float32)
    _apply_a(a_diag, a_x, a_y, a_z, is_dof, x_ref, b)
    return a_diag, a_x, a_y, a_z, b, is_dof


_RES = (256, 256, 256)
_TOL = 1e-6
_SEED = 0

_CYL_RADIUS = 0.18        # of min(res_x, res_y)


def _inputs():
    """Build the benchmark's linear system."""
    return init_poisson_system(*_RES, seed=_SEED)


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
    """Run one compiled poisson module from <folder>/<name>.so.

    Builds this benchmark's linear system and times the module with the
    protocol above.

    Returns (ms, x) -- GPU time in milliseconds and the solution. Prints
    nothing."""
    module = _load_ext(folder, name)
    a_diag, a_x, a_y, a_z, b, is_dof = _inputs()

    def prepare():
        solver = module.PoissonNeumann()
        solver.input(a_diag, a_x, a_y, a_z, b, is_dof, tol=_TOL)
        return solver

    ms, solver = _fastest_ms(prepare)

    x = np.empty_like(b)
    solver.output(x)
    return ms, x
