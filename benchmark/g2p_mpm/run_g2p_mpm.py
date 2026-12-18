"""Inputs and single-module driver for the pybind11 + CUDA `g2p_mpm`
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
def _fill_lattice(pos, nx, ny, nz, ox, oy, oz, h):
    """In place: lattice positions in physical units, x outermost."""
    for p in prange(nx * ny * nz):
        i = p // (ny * nz)
        j = (p // nz) % ny
        k = p % nz
        pos[0, p] = ox + (i + 0.5) * h
        pos[1, p] = oy + (j + 0.5) * h
        pos[2, p] = oz + (k + 0.5) * h


def timestep():
    """The explicit CFL timestep: Lame parameters from Young's modulus and
    Poisson's ratio, dt from the dilatational wave speed, scaled by the
    initial stretch since it inflates the effective stiffness."""
    mu = _E / (2.0 * (1.0 + _NU))
    la = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
    ds = _LEN_Y / _RES[1]
    c_p = math.sqrt((la + 2.0 * mu) / _RHO)
    return _CFL * ds / (c_p * max(_STRETCH, 1.0))


def _v_scale():
    """Velocity scale from the stored strain energy: for the fixed corotated
    model at the diagonal F0 the energy density is mu * sum (sigma_i - 1)^2
    (the J term vanishes, det F0 = 1)."""
    s = _STRETCH
    f0 = np.array([s, 1.0 / math.sqrt(s), 1.0 / math.sqrt(s)])
    psi0 = _E / (2.0 * (1.0 + _NU)) * float(np.sum((f0 - 1.0) ** 2))
    return math.sqrt(2.0 * psi0 / _RHO)


def init_particles(res_x, res_y, res_z, len_y, seed=0):
    """Build the benchmark's particle state."""
    ds = len_y / res_y
    k_lat = round(_PPC ** (1.0 / 3.0))
    assert k_lat ** 3 == _PPC, "_PPC must be a perfect cube"
    h = ds / k_lat

    s = _STRETCH
    f0 = np.array([s, 1.0 / math.sqrt(s), 1.0 / math.sqrt(s)])
    n_lat = np.maximum(np.round(_SIDE * f0 / h).astype(np.int64), 1)
    centre = 0.5 * np.array([res_x, res_y, res_z]) * ds
    origin = centre - 0.5 * n_lat * h

    total = int(np.prod(n_lat))
    par_p = np.empty((3, total), dtype=np.float32)
    _fill_lattice(par_p, int(n_lat[0]), int(n_lat[1]), int(n_lat[2]),
                  origin[0], origin[1], origin[2], h)

    rng = np.random.default_rng(seed)

    par_F = np.zeros((9, total), dtype=np.float32)
    for a in range(3):
        par_F[3 * a + a] = np.float32(f0[a])
    par_F += (_F_JITTER
              * (2.0 * rng.random((9, total), dtype=np.float32)
                 - np.float32(1.0))).astype(np.float32)

    order = rng.permutation(total)
    return (np.ascontiguousarray(par_p[:, order]),
            np.ascontiguousarray(par_F[:, order]))


def init_grid_velocity(res_x, res_y, res_z, seed=0):
    """Random grid velocity: three C-contiguous float32 fields of shape
    (res_x, res_y, res_z), each cell drawn uniformly in [-v, v] with v the
    strain-energy velocity scale. Deterministic in `seed`; a different stream
    from the particles' so neither draw disturbs the other."""
    rng = np.random.default_rng(seed + 1)
    v = np.float32(_v_scale())
    shape = (res_x, res_y, res_z)
    return tuple(
        (v * (2.0 * rng.random(shape, dtype=np.float32) - np.float32(1.0)))
        .astype(np.float32)
        for _ in range(3))


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_RHO = 1.0e3       # rest density [kg/m^3]
_E = 1.0e5         # Young's modulus [Pa]
_NU = 0.3          # Poisson's ratio
_SIDE = 0.5        # rest cube edge length, in physical units
_STRETCH = 1.30    # isochoric stretch applied along x
_PPC = 8           # particles per grid cell (a 2x2x2 sub-cell lattice)
_CFL = 0.25        # CFL number for the timestep
_F_JITTER = 0.05   # per-entry deformation-gradient jitter


def _inputs():
    """Build the benchmark's particle state and grid velocity."""
    par_p, par_F = init_particles(*_RES, _LEN_Y, seed=_SEED)
    u_x, u_y, u_z = init_grid_velocity(*_RES, seed=_SEED)
    return par_p, par_F, u_x, u_y, u_z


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

    Returns (ms, (o_p, o_u, o_F)) -- GPU time in milliseconds and the updated
    particle positions, velocities and deformation gradients. Prints nothing."""
    module = _load_ext(folder, name)
    par_p, par_F, u_x, u_y, u_z = _inputs()
    dt = timestep()

    def prepare():
        g2p = module.G2pMpm()
        g2p.input(par_p, par_F, u_x, u_y, u_z, len_y=_LEN_Y, dt=dt)
        return g2p

    ms, g2p = _fastest_ms(prepare)

    n = par_p.shape[1]
    o_p = np.empty((3, n), dtype=np.float32)
    o_u = np.empty((3, n), dtype=np.float32)
    o_F = np.empty((9, n), dtype=np.float32)
    g2p.output(o_p, o_u, o_F)
    return ms, (o_p, o_u, o_F)
