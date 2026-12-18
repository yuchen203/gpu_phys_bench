"""Inputs and single-module driver for the pybind11 + CUDA `mpm_semi_implicit`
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


def material():
    """Lame parameters, particle mass and rest volume, and the implicit
    timestep, derived from the material and lattice constants."""
    mu = _E / (2.0 * (1.0 + _NU))
    la = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))

    ds = _LEN_Y / _RES[1]
    k_lat = round(_PPC ** (1.0 / 3.0))
    h = ds / k_lat
    det0 = 1.0                       # the stretch is isochoric
    p_vol = h ** 3 / det0
    p_mass = _RHO * p_vol

    c_p = math.sqrt((la + 2.0 * mu) / _RHO)
    dt_cfl = _CFL * ds / (c_p * max(_STRETCH, 1.0))
    return mu, la, p_mass, p_vol, _DT_MULT * dt_cfl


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

    psi0 = _E / (2.0 * (1.0 + _NU)) * float(np.sum((f0 - 1.0) ** 2))
    v_scale = math.sqrt(2.0 * psi0 / _RHO)
    par_u = (v_scale
             * (2.0 * rng.random((3, total), dtype=np.float32)
                - np.float32(1.0))).astype(np.float32)

    par_F = np.zeros((9, total), dtype=np.float32)
    for a in range(3):
        par_F[3 * a + a] = np.float32(f0[a])
    par_F += (_F_JITTER
              * (2.0 * rng.random((9, total), dtype=np.float32)
                 - np.float32(1.0))).astype(np.float32)

    order = rng.permutation(total)
    return (np.ascontiguousarray(par_p[:, order]),
            np.ascontiguousarray(par_u[:, order]),
            np.ascontiguousarray(par_F[:, order]))


_RES = (256, 256, 256)
_LEN_Y = 1.0
_SEED = 0
_RHO = 1.0e3       # rest density [kg/m^3]
_E = 1.0e5         # Young's modulus [Pa]
_NU = 0.3          # Poisson's ratio
_SIDE = 0.5        # rest cube edge length, in physical units
_STRETCH = 1.30    # isochoric stretch applied along x
_PPC = 8           # particles per grid cell (a 2x2x2 sub-cell lattice)
_CFL = 0.25        # CFL number defining the reference explicit step
_DT_MULT = 16.0    # semi-implicit step, as a multiple of that reference
_F_JITTER = 0.05   # per-entry deformation-gradient jitter

_TOL = 1e-5


def _inputs():
    """Build the benchmark's particle state."""
    return init_particles(*_RES, _LEN_Y, seed=_SEED)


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

    Returns (ms, (o_p, o_u, o_F, o_ux, o_uy, o_uz)) -- GPU time in
    milliseconds, the particle positions, velocities and deformation gradients
    after the step, and the grid velocity the solve settled on. Prints
    nothing."""
    module = _load_ext(folder, name)
    par_p, par_u, par_F = _inputs()
    res_x, res_y, res_z = _RES
    mu, la, p_mass, p_vol, dt = material()

    def prepare():
        step = module.MpmSemiImplicit()
        step.input(par_p, par_u, par_F,
                   res_x=res_x, res_y=res_y, res_z=res_z, len_y=_LEN_Y,
                   dt=dt, mu=mu, la=la, p_mass=p_mass, p_vol=p_vol, tol=_TOL)
        return step

    ms, step = _fastest_ms(prepare)

    n = par_p.shape[1]
    o_p = np.empty((3, n), dtype=np.float32)
    o_u = np.empty((3, n), dtype=np.float32)
    o_F = np.empty((9, n), dtype=np.float32)
    grid = tuple(np.empty((res_x, res_y, res_z), dtype=np.float32) for _ in range(3))
    step.output(o_p, o_u, o_F, *grid)
    return ms, (o_p, o_u, o_F) + grid
