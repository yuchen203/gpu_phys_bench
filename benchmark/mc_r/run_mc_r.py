"""Inputs and single-module driver for the pybind11 + CUDA `mc_r` benchmark."""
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
def _fill_phi(phi, cx, cy, radius):
    """Signed distance to the solid cylinder at the grid nodes, positive in
    fluid."""
    mx, my, mz = phi.shape
    for i in prange(mx):
        dx = i - cx
        for j in range(my):
            dy = j - cy
            d = math.sqrt(dx * dx + dy * dy) - radius
            for k in range(mz):
                phi[i, j, k] = d


@njit(cache=True, parallel=True, fastmath=False)
def _fill_w(w_x, w_y, w_z, phi):
    """The open fraction of every MAC face, from the solid's distance field at
    the nodes."""
    rx = w_y.shape[0]
    ry = w_x.shape[1]
    rz = w_x.shape[2]
    for i in prange(rx + 1):
        for j in range(ry):
            for k in range(rz):
                w_x[i, j, k] = _area_open(phi[i, j, k], phi[i, j + 1, k],
                                          phi[i, j + 1, k + 1], phi[i, j, k + 1])
    for i in prange(rx):
        for j in range(ry + 1):
            for k in range(rz):
                w_y[i, j, k] = _area_open(phi[i, j, k], phi[i + 1, j, k],
                                          phi[i + 1, j, k + 1], phi[i, j, k + 1])
    for i in prange(rx):
        for j in range(ry):
            for k in range(rz + 1):
                w_z[i, j, k] = _area_open(phi[i, j, k], phi[i + 1, j, k],
                                          phi[i + 1, j + 1, k], phi[i, j + 1, k])


def make_weights(res_x, res_y, res_z):
    """The open fraction of every MAC face, in the staggered shapes the module
    is given the velocity in."""
    cx, cy = 0.5 * res_x, 0.5 * res_y
    radius = _CYL_RADIUS * min(res_x, res_y)

    phi = np.empty((res_x + 1, res_y + 1, res_z + 1), dtype=np.float32)
    _fill_phi(phi, cx, cy, radius)

    w_x = np.empty((res_x + 1, res_y, res_z), dtype=np.float32)
    w_y = np.empty((res_x, res_y + 1, res_z), dtype=np.float32)
    w_z = np.empty((res_x, res_y, res_z + 1), dtype=np.float32)
    _fill_w(w_x, w_y, w_z, phi)

    w_x[0] = 0.0; w_x[res_x] = 0.0
    w_y[:, 0] = 0.0; w_y[:, res_y] = 0.0
    w_z[:, :, 0] = 0.0; w_z[:, :, res_z] = 0.0
    for w in (w_x, w_y, w_z):
        w[w < _MIN_OPEN] = 0.0
    return w_x, w_y, w_z


def _mode_amplitudes(rng, n_modes, kmax, ds, lengths):
    """Draw (n, amp) for each mode: integer half-wave counts n and an amplitude
    that leaves the mode divergence-free on the staggered grid."""
    out = []
    while len(out) < n_modes:
        n = rng.integers(1, kmax + 1, size=3)
        k = np.pi * n / lengths
        kappa = 2.0 * np.sin(k * ds / 2.0)
        kappa = kappa / np.linalg.norm(kappa)
        r = rng.standard_normal(3)
        amp = r - np.dot(r, kappa) * kappa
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


def init_velocity(res_x, res_y, res_z, len_y, weights, seed=0):
    """Build the benchmark's initial MAC velocity field."""
    ds = len_y / res_y
    res = np.array([res_x, res_y, res_z])
    lengths = res * ds

    rng = np.random.default_rng(seed)
    modes = _mode_amplitudes(rng, _MODES, _KMAX, ds, lengths)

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

    for u, w in zip((u_x, u_y, u_z), weights):
        u[w == 0.0] = 0.0
    return u_x, u_y, u_z


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0

_MODES = 48
_KMAX = 32
_SPEED = 1.0

_DT = 0.008

_CYL_RADIUS = 0.18        # of min(res_x, res_y)
_MIN_OPEN = 1e-2

_TOL = 1e-4


def _inputs():
    """Build the benchmark's initial velocity field and face weights."""
    w = make_weights(*_RES)
    return init_velocity(*_RES, _LEN_Y, w, seed=_SEED) + w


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

    Builds this benchmark's velocity field and face weights and times the
    module with the protocol above.

    Returns (ms, (o_x, o_y, o_z)) -- GPU time in milliseconds and the velocity
    field after the step. Prints nothing."""
    module = _load_ext(folder, name)
    u_x, u_y, u_z, w_x, w_y, w_z = _inputs()

    def prepare():
        step = module.McR()
        step.input(u_x, u_y, u_z, w_x, w_y, w_z, dt=_DT, len_y=_LEN_Y, tol=_TOL)
        return step

    ms, step = _fastest_ms(prepare)

    o_x = np.empty_like(u_x)
    o_y = np.empty_like(u_y)
    o_z = np.empty_like(u_z)
    step.output(o_x, o_y, o_z)
    return ms, (o_x, o_y, o_z)
