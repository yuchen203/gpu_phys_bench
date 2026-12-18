"""Inputs and single-module driver for the pybind11 + CUDA
`surface_tension_sdf` benchmark."""
import importlib.util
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


def _rotation(ax, ay, az):
    """A rotation matrix from three Euler angles, applied X then Y then Z."""
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


@njit(cache=True, parallel=True, fastmath=False)
def _fill_phi(phi, ds, cx, cy, cz, ra, rb, rc, rt):
    """The signed distance to a tilted ellipsoid, at every cell centre."""
    nx, ny, nz = phi.shape
    for i in prange(nx):
        px = (i + 0.5) * ds - cx
        for j in range(ny):
            py = (j + 0.5) * ds - cy
            for k in range(nz):
                pz = (k + 0.5) * ds - cz
                qx = rt[0, 0] * px + rt[0, 1] * py + rt[0, 2] * pz
                qy = rt[1, 0] * px + rt[1, 1] * py + rt[1, 2] * pz
                qz = rt[2, 0] * px + rt[2, 1] * py + rt[2, 2] * pz
                ax, ay, az = qx / ra, qy / rb, qz / rc
                k0 = np.sqrt(ax * ax + ay * ay + az * az)
                bx, by, bz = ax / ra, ay / rb, az / rc
                k1 = np.sqrt(bx * bx + by * by + bz * bz)
                if k1 > 0.0:
                    phi[i, j, k] = k0 * (k0 - 1.0) / k1
                else:
                    phi[i, j, k] = -min(ra, min(rb, rc))


def init_phi(res_x, res_y, res_z, len_y):
    """Build the benchmark's level set."""
    ds = len_y / res_y
    phi = np.empty((res_x, res_y, res_z), dtype=np.float32)
    rt = np.ascontiguousarray(_rotation(*_EULER).T)
    _fill_phi(phi, ds, _CENTRE[0], _CENTRE[1], _CENTRE[2],
              _RADII[0], _RADII[1], _RADII[2], rt)
    return phi


_RES = (512, 512, 512)
_LEN_Y = 1.0
_BAND = 3.0                       # band half-width, in cells
_SIGMA = 0.0728                   # surface tension of water, N/m
_CENTRE = (0.5, 0.5, 0.5)         # ellipsoid centre, physical units
_RADII = (0.32, 0.20, 0.26)       # semi-axes, physical units
_EULER = (0.37, 0.61, 0.23)       # tilt, radians


def params():
    """The domain length, the band half-width in cells, and the coefficient."""
    return _LEN_Y, _BAND, _SIGMA


def _inputs():
    """Build the benchmark's level set."""
    return init_phi(*_RES, _LEN_Y)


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

    Returns (ms, o_f) -- GPU time in milliseconds and the surface tension
    force, shape (3, res_x, res_y, res_z). Prints nothing."""
    module = _load_ext(folder, name)
    phi = _inputs()
    len_y, band, sigma = params()

    def prepare():
        st = module.SurfaceTensionSdf()
        st.input(phi, len_y=len_y, band=band, sigma=sigma)
        return st

    ms, st = _fastest_ms(prepare)

    o_f = np.empty((3,) + phi.shape, dtype=np.float32)
    st.output(o_f)
    return ms, o_f
