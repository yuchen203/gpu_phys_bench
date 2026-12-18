"""Inputs and single-module driver for the pybind11 + CUDA `cahn_hilliard`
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


_C = np.array([[0, 0, 0],
               [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
               [1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0],
               [1, 0, 1], [-1, 0, -1], [1, 0, -1], [-1, 0, 1],
               [0, 1, 1], [0, -1, -1], [0, 1, -1], [0, -1, 1]], dtype=np.int64)
_W = np.array([1.0 / 3.0] + [1.0 / 18.0] * 6 + [1.0 / 36.0] * 12, dtype=np.float64)


@njit(cache=True, fastmath=False)
def _rand01(k):
    """A deterministic per-index uniform, from a splitmix hash."""
    x = np.uint64(k) * np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return np.float64(x >> np.uint64(40)) / 16777216.0


@njit(cache=True, parallel=True, fastmath=False)
def _fill_phi(phi, rx, ry, rz, cx, cy, cz, rad, width, reach):
    """The order parameter: a tanh profile in the signed distance to the
    nearest drop surface, negative inside a drop."""
    for c in prange(rx * ry * rz):
        phi[c] = 1.0
    for s in range(cx.shape[0]):
        r = rad[s]
        span = int(r + reach) + 1
        n0 = 2 * span + 1
        for t in prange(n0 * n0 * n0):
            di = t // (n0 * n0) - span
            dj = (t // n0) % n0 - span
            dk = t % n0 - span
            d2 = float(di * di + dj * dj + dk * dk)
            if d2 > (r + reach) * (r + reach):
                continue
            d = math.sqrt(d2) - r
            i = (cx[s] + di) % rx
            j = (cy[s] + dj) % ry
            k = (cz[s] + dk) % rz
            c = (i * ry + j) * rz + k
            v = 0.5 * (1.0 + math.tanh(2.0 * d / width))
            if v < phi[c]:
                phi[c] = v


def _place_drops(rx, ry, rz, n_try, r_lo, r_hi, gap, seed):
    """Drop centres and radii, placed by rejection so no two surfaces come
    within `gap` cells of each other across the periodic grid."""
    cx, cy, cz, rad = [], [], [], []
    for t in range(n_try):
        b = (seed * 977 + t) * 7919 + 1
        x = int(_rand01(b) * rx)
        y = int(_rand01(b + 1) * ry)
        z = int(_rand01(b + 2) * rz)
        r = r_lo + (r_hi - r_lo) * _rand01(b + 3)
        ok = True
        for s in range(len(rad)):
            dx = abs(x - cx[s]); dx = min(dx, rx - dx)
            dy = abs(y - cy[s]); dy = min(dy, ry - dy)
            dz = abs(z - cz[s]); dz = min(dz, rz - dz)
            if math.sqrt(dx * dx + dy * dy + dz * dz) < r + rad[s] + gap:
                ok = False
                break
        if ok:
            cx.append(x); cy.append(y); cz.append(z); rad.append(r)
    return (np.array(cx, dtype=np.int64), np.array(cy, dtype=np.int64),
            np.array(cz, dtype=np.int64), np.array(rad, dtype=np.float64))


@njit(cache=True, parallel=True, fastmath=False)
def _fill_u(ux, uy, uz, rx, ry, rz, mach, kx, ky, kz):
    """An ABC flow: divergence-free, periodic, and with no preferred axis."""
    for c in prange(rx * ry * rz):
        i = c // (ry * rz)
        j = (c // rz) % ry
        m = c % rz
        x = kx * i
        y = ky * j
        z = kz * m
        ux[c] = mach * (math.sin(z) + math.cos(y))
        uy[c] = mach * (math.sin(x) + math.cos(z))
        uz[c] = mach * (math.sin(y) + math.cos(x))


@njit(cache=True, parallel=True, fastmath=False)
def _fill_h(h, phi, mu, ux, uy, uz, C, W, eta, neq, seed, ncells):
    """Every direction's row: its equilibrium plus a perturbation carrying no
    phi at all."""
    for c in prange(ncells):
        p = phi[c]
        m = mu[c]
        vx = ux[c]; vy = uy[c]; vz = uz[c]
        tot = 0.0
        for i in range(19):
            base = (seed * 19 + i + 1) * (ncells + 1)
            tot += neq * W[i] * (2.0 * _rand01(base + c) - 1.0)
        for i in range(19):
            base = (seed * 19 + i + 1) * (ncells + 1)
            pert = neq * W[i] * (2.0 * _rand01(base + c) - 1.0)
            if i == 0:
                he = p + (W[0] - 1.0) * eta * m
            else:
                cu = C[i, 0] * vx + C[i, 1] * vy + C[i, 2] * vz
                he = W[i] * (eta * m + 3.0 * p * cu)
            h[i, c] = he + pert - W[i] * tot


def _lap(phi3):
    """The lattice Laplacian of the order parameter, periodic."""
    acc = np.zeros_like(phi3)
    for i in range(1, 19):
        acc += _W[i] * np.roll(phi3, (-_C[i, 0], -_C[i, 1], -_C[i, 2]), axis=(0, 1, 2))
    return 6.0 * (acc + _W[0] * phi3 - phi3)


def init_state(seed=0):
    """Build the benchmark's distributions and velocity field."""
    rx, ry, rz = _RES
    ncells = rx * ry * rz

    cx, cy, cz, rad = _place_drops(rx, ry, rz, _N_TRY, _R_LO, _R_HI, _GAP, seed)
    phi = np.empty(ncells)
    _fill_phi(phi, rx, ry, rz, cx, cy, cz, rad, _WIDTH, _REACH)

    phi3 = phi.reshape(rx, ry, rz)
    mu = (4.0 * _BETA * phi3 * (phi3 - 1.0) * (phi3 - 0.5)
          - _KAPPA * _lap(phi3)).reshape(ncells)

    kx = 2.0 * math.pi * _PERIODS / rx
    ky = 2.0 * math.pi * _PERIODS / ry
    kz = 2.0 * math.pi * _PERIODS / rz
    ux = np.empty(ncells); uy = np.empty(ncells); uz = np.empty(ncells)
    _fill_u(ux, uy, uz, rx, ry, rz, _MACH, kx, ky, kz)

    eta = 3.0 * _MOBILITY / (_TAU_PHI - 0.5)
    h = np.empty((19, ncells), dtype=np.float32)
    _fill_h(h, phi, mu, ux, uy, uz, _C, _W, eta, _NEQ, seed, ncells)

    u = np.empty((3, ncells), dtype=np.float32)
    u[0] = ux; u[1] = uy; u[2] = uz
    return h.reshape(19, rx, ry, rz), u.reshape(3, rx, ry, rz)


_RES = (272, 256, 240)   # res_x, res_y, res_z
_PERIODS = 4             # periods of the velocity field across each axis
_MACH = 0.05             # velocity scale, lattice units

_SIGMA = 0.05
_WIDTH = 5.0
_BETA = 12.0 * _SIGMA / _WIDTH
_KAPPA = 1.5 * _SIGMA * _WIDTH
_REACH = 8.0 * _WIDTH     # distance past which tanh has saturated in float32

_N_TRY = 4000            # placement attempts; how many are accepted is what it is
_R_LO = 14.0
_R_HI = 36.0
_GAP = 6.0 * _WIDTH      # least separation between two drop surfaces, in cells

_TAU_PHI = 0.8
_MOBILITY = 0.15

_NEQ = 0.3
_SEED = 0


def params():
    """The relaxation time, the mobility, and the two free-energy coefficients."""
    return _TAU_PHI, _MOBILITY, _BETA, _KAPPA


def _inputs():
    """Build the benchmark's distributions and velocity field."""
    return init_state(seed=_SEED)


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

    Drives the module on this file's example inputs with the timing
    protocol above.

    Returns (ms, o_h) -- GPU time in milliseconds and the distributions after
    the full step. Prints nothing."""
    module = _load_ext(folder, name)
    par_h, par_u = _inputs()
    tau_phi, mobility, beta, kappa = params()

    def prepare():
        solver = module.CahnHilliard()
        solver.input(par_h, par_u, tau_phi=tau_phi, mobility=mobility,
                     beta=beta, kappa=kappa)
        return solver

    ms, solver = _fastest_ms(prepare)

    o_h = np.empty_like(par_h)
    solver.output(o_h)
    return ms, o_h
