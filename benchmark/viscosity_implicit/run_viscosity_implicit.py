"""Inputs and single-module driver for the pybind11 + CUDA
`viscosity_implicit` benchmark."""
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


def _mode_amplitudes(rng, n_modes, kmax):
    """Draw (n, amp) for each mode: integer half-wave counts n and an amplitude
    falling off with |k|."""
    out = []
    while len(out) < n_modes:
        n = rng.integers(1, kmax + 1, size=3)
        amp = rng.standard_normal(3)
        if np.linalg.norm(amp) < 1e-6:
            continue
        out.append((n, amp / np.linalg.norm(n)))
    return out


def _fill(field, axis, off, res, ds, modes, lengths):
    """Accumulate every mode into one face-centered component. `axis` says
    which of the three factors is the sine; `off` is the staggered offset."""
    coords = []
    for d in range(3):
        idx = np.arange(field.shape[d], dtype=np.float64)
        coords.append((idx + off[d]) * ds)
    for n, amp in modes:
        k = np.pi * n / lengths
        fac = []
        for d in range(3):
            t = k[d] * coords[d]
            fac.append(np.sin(t) if d == axis else np.cos(t))
        field += (amp[axis] * fac[0][:, None, None]
                  * (fac[1][:, None] * fac[2][None, :])[None, :, :]).astype(np.float32)


@njit(cache=True, fastmath=False)
def _frac_neg(a, b):
    """Fraction of the segment between two samples on which a field is
    negative, the zero crossing placed by linear interpolation."""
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
        for _ in range(4):
            if p0 >= 0.0:
                break
            p0, p1, p2, p3 = p1, p2, p3, p0
        return 1.0 - 0.5 * (1.0 - _frac_neg(p0, p3)) * (1.0 - _frac_neg(p0, p1))
    if n == 1:
        for _ in range(4):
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
def _phi(x, y, cx, cy, radius):
    """Signed distance to the cylinder in cell units, positive in fluid. The
    cylinder runs the full height of the domain, so it is radial in x and y and
    does not involve z."""
    return math.sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) - radius


@njit(cache=True, parallel=True, fastmath=False)
def _fill_weights(w, axis, comp, cx, cy, radius):
    """One direction's open fractions for one component."""
    nx, ny, nz = w.shape
    ox = 1.0 if comp == 0 else 0.5
    oy = 1.0 if comp == 1 else 0.5
    oz = 1.0 if comp == 2 else 0.5
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                fx = i + ox - (0.5 if axis == 0 else 0.0)
                fy = j + oy - (0.5 if axis == 1 else 0.0)
                if axis == 0:
                    p0 = _phi(fx, fy - 0.5, cx, cy, radius)
                    p1 = _phi(fx, fy + 0.5, cx, cy, radius)
                    p2 = p1
                    p3 = p0                  # phi does not vary along z
                elif axis == 1:
                    p0 = _phi(fx - 0.5, fy, cx, cy, radius)
                    p1 = _phi(fx + 0.5, fy, cx, cy, radius)
                    p2 = p1
                    p3 = p0
                else:
                    p0 = _phi(fx - 0.5, fy - 0.5, cx, cy, radius)
                    p1 = _phi(fx + 0.5, fy - 0.5, cx, cy, radius)
                    p2 = _phi(fx + 0.5, fy + 0.5, cx, cy, radius)
                    p3 = _phi(fx - 0.5, fy + 0.5, cx, cy, radius)
                v = _area_neg(-p0, -p1, -p2, -p3)
                if axis != comp:
                    idx = i if axis == 0 else (j if axis == 1 else k)
                    end = (nx if axis == 0 else (ny if axis == 1 else nz)) - 1
                    if idx == 0 or idx == end:
                        v = 0.0          # a wall this component slips along
                w[i, j, k] = v


def make_weights(res_x, res_y, res_z):
    """The nine weight arrays, three per velocity component."""
    cx, cy = 0.5 * res_x, 0.5 * res_y
    radius = _CYL_RADIUS * min(res_x, res_y)
    out = []
    for comp in range(3):
        u = [res_x, res_y, res_z]
        u[comp] -= 1
        for axis in range(3):
            shape = list(u)
            shape[axis] += 1
            w = np.empty(tuple(shape), dtype=np.float32)
            _fill_weights(w, axis, comp, cx, cy, radius)
            out.append(np.ascontiguousarray(w))
    return tuple(out)


def zero_inside_solid(fields, res_x, res_y, res_z):
    """Zero the example's velocity over a region inside the cylinder, in place."""
    cx, cy = 0.5 * res_x, 0.5 * res_y
    radius = _CYL_RADIUS * min(res_x, res_y)
    for comp, f in enumerate(fields):
        ox = 1.0 if comp == 0 else 0.5
        oy = 1.0 if comp == 1 else 0.5
        x = np.arange(f.shape[0], dtype=np.float64) + ox
        y = np.arange(f.shape[1], dtype=np.float64) + oy
        far = np.hypot(np.abs(x - cx)[:, None] + 0.5, np.abs(y - cy)[None, :] + 0.5)
        f[far < radius] = 0.0
    return fields


def init_velocity(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's velocity field."""
    ds = len_y / res_y
    res = np.array([res_x, res_y, res_z])
    lengths = res * ds

    rng = np.random.default_rng(seed)
    modes = _mode_amplitudes(rng, _MODES, _KMAX)

    u_x = np.zeros((res_x + 1, res_y, res_z), dtype=np.float32)
    u_y = np.zeros((res_x, res_y + 1, res_z), dtype=np.float32)
    u_z = np.zeros((res_x, res_y, res_z + 1), dtype=np.float32)
    _fill(u_x, 0, (0.0, 0.5, 0.5), res, ds, modes, lengths)
    _fill(u_y, 1, (0.5, 0.0, 0.5), res, ds, modes, lengths)
    _fill(u_z, 2, (0.5, 0.5, 0.0), res, ds, modes, lengths)

    peak = max(np.abs(u_x).max(), np.abs(u_y).max(), np.abs(u_z).max())
    s = np.float32(_SPEED / peak)
    u_x *= s
    u_y *= s
    u_z *= s
    return u_x, u_y, u_z


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0

_MODES = 48
_KMAX = 32
_SPEED = 1.0

_ALPHA = 100.0
_DT = 1.0
_NU = _ALPHA * (_LEN_Y / _RES[1]) ** 2 / _DT

_CYL_RADIUS = 0.18        # of min(res_x, res_y)

_TOL = 3e-4


def alpha():
    """The coefficient the systems are built from, nu * dt / ds^2."""
    ds = _LEN_Y / _RES[1]
    return _NU * _DT / (ds * ds)


def _inputs():
    """Build the benchmark's velocity field and the solid's cut-cell weights."""
    fields = init_velocity(*_RES, _LEN_Y, seed=_SEED)
    fields = zero_inside_solid(list(fields), *_RES)
    return tuple(fields) + make_weights(*_RES)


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

    Builds this benchmark's velocity field and weights and times the module
    with the protocol above.

    Returns (ms, (o_x, o_y, o_z)) -- GPU time in milliseconds and the diffused
    velocity field. Prints nothing."""
    module = _load_ext(folder, name)
    inputs = _inputs()
    u_x, u_y, u_z = inputs[:3]

    def prepare():
        solver = module.ViscosityImplicit()
        solver.input(*inputs, nu=_NU, dt=_DT, len_y=_LEN_Y, tol=_TOL)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_x = np.empty_like(u_x)
    o_y = np.empty_like(u_y)
    o_z = np.empty_like(u_z)
    solver.output(o_x, o_y, o_z)
    return ms, (o_x, o_y, o_z)
