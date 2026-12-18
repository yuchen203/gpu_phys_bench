"""Inputs and single-module driver for the pybind11 + CUDA `advect_rk3` benchmark."""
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
def _fill_mac(out, offx, offy, offz, ds, kvec, amp, phase):
    """One MAC component: sum_m amp[m]*sin(2*pi*k[m].p + phase[m]), scaled by
    1/sqrt(nmodes), sampled at this field's own staggered offset."""
    nx, ny, nz = out.shape
    nmodes = kvec.shape[0]
    scale = 1.0 / math.sqrt(nmodes)
    two_pi = 2.0 * math.pi
    for i in prange(nx):
        px = (i + offx) * ds
        for j in range(ny):
            py = (j + offy) * ds
            for k in range(nz):
                pz = (k + offz) * ds
                v = 0.0
                for m in range(nmodes):
                    v += amp[m] * math.sin(
                        two_pi * (kvec[m, 0] * px
                                  + kvec[m, 1] * py
                                  + kvec[m, 2] * pz) + phase[m])
                out[i, j, k] = v * scale


def init_random_velocity(res_x, res_y, res_z, len_y, seed=0):
    """MAC velocity fields from a band-limited random field, deterministic in
    `seed`: _NUM_MODES sinusoids per component, integer wavevectors drawn from
    [-_KMAX, _KMAX]^3, random per-component amplitudes and phases."""
    ds = len_y / res_y

    rng = np.random.default_rng(seed)
    kvec = rng.integers(-_KMAX, _KMAX + 1,
                        size=(_NUM_MODES, 3)).astype(np.float32)
    amp = rng.standard_normal(size=(_NUM_MODES, 3), dtype=np.float32)
    phase = (rng.random((_NUM_MODES, 3), dtype=np.float32)
             * np.float32(2.0 * math.pi))

    u_x = np.empty((res_x + 1, res_y, res_z), dtype=np.float32)
    u_y = np.empty((res_x, res_y + 1, res_z), dtype=np.float32)
    u_z = np.empty((res_x, res_y, res_z + 1), dtype=np.float32)

    _fill_mac(u_x, 0.0, 0.5, 0.5, ds, kvec,
              np.ascontiguousarray(amp[:, 0]), np.ascontiguousarray(phase[:, 0]))
    _fill_mac(u_y, 0.5, 0.0, 0.5, ds, kvec,
              np.ascontiguousarray(amp[:, 1]), np.ascontiguousarray(phase[:, 1]))
    _fill_mac(u_z, 0.5, 0.5, 0.0, ds, kvec,
              np.ascontiguousarray(amp[:, 2]), np.ascontiguousarray(phase[:, 2]))
    return u_x, u_y, u_z


_RES = (256, 256, 256)
_LEN_Y = 1.0
_DT = 0.02
_SEED = 0
_NUM_MODES = 16    # sinusoids summed per velocity component
_KMAX = 3          # largest integer wavenumber per axis


def _inputs():
    """Build the benchmark's MAC velocity fields."""
    return init_random_velocity(*_RES, _LEN_Y, seed=_SEED)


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
    """Run one compiled advect module from <folder>/<name>.so.

    Builds this benchmark's input fields and times the module with the
    protocol above.

    Returns (ms, (o_x, o_y, o_z)) -- GPU time in milliseconds and the advected
    MAC fields. Prints nothing."""
    module = _load_ext(folder, name)
    u_x, u_y, u_z = _inputs()

    def prepare():
        adv = module.AdvectRk3()
        adv.input(u_x, u_y, u_z, dt=_DT, len_y=_LEN_Y)
        return adv

    ms, adv = _fastest_ms(prepare)

    o_x = np.empty_like(u_x)
    o_y = np.empty_like(u_y)
    o_z = np.empty_like(u_z)
    adv.output(o_x, o_y, o_z)
    return ms, (o_x, o_y, o_z)
