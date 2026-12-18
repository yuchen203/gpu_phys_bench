"""Reference-vs-generated comparison for the `mpm_semi_implicit` benchmark.

Builds on run_mpm_semi_implicit.py, which owns the inputs and the single-module
driver, so both sides of the comparison go through exactly the same code path.

    python script/eval_single_harness.py --test mpm_semi_implicit
"""
import importlib.util
import math
import os
import sys

import numpy as np
from numba import njit, prange


def _load_sibling(name):
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_script(name):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "script",
                        name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_run = _load_sibling("run_mpm_semi_implicit")
_hidden = _load_sibling("hidden_run_mpm_semi_implicit")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")

_RESIDUAL_SLACK = 2.0

_TOL_G2P = 1e-4

TIME_LIMIT_MIN = 60


@njit(cache=True, fastmath=False)
def _scatter_mass_mom(par_p, par_u, ds, p_mass, mass, mom):
    inv_ds = 1.0 / ds
    for n in range(par_p.shape[1]):
        gx = par_p[0, n] * inv_ds
        gy = par_p[1, n] * inv_ds
        gz = par_p[2, n] * inv_ds
        bx = int(math.floor(gx - 1.0)); by = int(math.floor(gy - 1.0)); bz = int(math.floor(gz - 1.0))
        tx = gx - bx - 0.5; ty = gy - by - 0.5; tz = gz - bz - 0.5
        wx = (0.5 * (1.5 - tx) ** 2, 0.75 - (tx - 1.0) ** 2, 0.5 * (tx - 0.5) ** 2)
        wy = (0.5 * (1.5 - ty) ** 2, 0.75 - (ty - 1.0) ** 2, 0.5 * (ty - 0.5) ** 2)
        wz = (0.5 * (1.5 - tz) ** 2, 0.75 - (tz - 1.0) ** 2, 0.5 * (tz - 0.5) ** 2)
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    w = wx[a] * wy[b] * wz[c]
                    i = bx + a; j = by + b; k = bz + c
                    mass[i, j, k] += w * p_mass
                    mom[0, i, j, k] += w * p_mass * par_u[0, n]
                    mom[1, i, j, k] += w * p_mass * par_u[1, n]
                    mom[2, i, j, k] += w * p_mass * par_u[2, n]


@njit(cache=True, fastmath=False)
def _polar(F, R):
    for a in range(3):
        for b in range(3):
            R[a, b] = F[a, b]
    for _ in range(12):
        det = (R[0, 0] * (R[1, 1] * R[2, 2] - R[1, 2] * R[2, 1])
               - R[0, 1] * (R[1, 0] * R[2, 2] - R[1, 2] * R[2, 0])
               + R[0, 2] * (R[1, 0] * R[2, 1] - R[1, 1] * R[2, 0]))
        a00 = (R[1, 1] * R[2, 2] - R[1, 2] * R[2, 1]) / det
        a10 = (R[0, 2] * R[2, 1] - R[0, 1] * R[2, 2]) / det
        a20 = (R[0, 1] * R[1, 2] - R[0, 2] * R[1, 1]) / det
        a01 = (R[1, 2] * R[2, 0] - R[1, 0] * R[2, 2]) / det
        a11 = (R[0, 0] * R[2, 2] - R[0, 2] * R[2, 0]) / det
        a21 = (R[0, 2] * R[1, 0] - R[0, 0] * R[1, 2]) / det
        a02 = (R[1, 0] * R[2, 1] - R[1, 1] * R[2, 0]) / det
        a12 = (R[0, 1] * R[2, 0] - R[0, 0] * R[2, 1]) / det
        a22 = (R[0, 0] * R[1, 1] - R[0, 1] * R[1, 0]) / det
        R[0, 0] = 0.5 * (R[0, 0] + a00); R[0, 1] = 0.5 * (R[0, 1] + a01); R[0, 2] = 0.5 * (R[0, 2] + a02)
        R[1, 0] = 0.5 * (R[1, 0] + a10); R[1, 1] = 0.5 * (R[1, 1] + a11); R[1, 2] = 0.5 * (R[1, 2] + a12)
        R[2, 0] = 0.5 * (R[2, 0] + a20); R[2, 1] = 0.5 * (R[2, 1] + a21); R[2, 2] = 0.5 * (R[2, 2] + a22)


@njit(cache=True, parallel=True, fastmath=False)
def _per_particle(par_p, par_F, ux, uy, uz, vx0, vy0, vz0, ds, dt, mu, la, p_vol,
                  B, B0, out_p, out_u, out_F):
    inv_ds = 1.0 / ds
    for n in prange(par_p.shape[1]):
        gx = par_p[0, n] * inv_ds
        gy = par_p[1, n] * inv_ds
        gz = par_p[2, n] * inv_ds
        bx = int(math.floor(gx - 1.0)); by = int(math.floor(gy - 1.0)); bz = int(math.floor(gz - 1.0))
        tx = gx - bx - 0.5; ty = gy - by - 0.5; tz = gz - bz - 0.5
        wx = (0.5 * (1.5 - tx) ** 2, 0.75 - (tx - 1.0) ** 2, 0.5 * (tx - 0.5) ** 2)
        wy = (0.5 * (1.5 - ty) ** 2, 0.75 - (ty - 1.0) ** 2, 0.5 * (ty - 0.5) ** 2)
        wz = (0.5 * (1.5 - tz) ** 2, 0.75 - (tz - 1.0) ** 2, 0.5 * (tz - 0.5) ** 2)
        dxa = (tx - 1.5, -2.0 * (tx - 1.0), tx - 0.5)
        dya = (ty - 1.5, -2.0 * (ty - 1.0), ty - 0.5)
        dza = (tz - 1.5, -2.0 * (tz - 1.0), tz - 0.5)

        vp = np.zeros(3)
        G = np.zeros((3, 3))
        G0 = np.zeros((3, 3))
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    w = wx[a] * wy[b] * wz[c]
                    gw0 = dxa[a] * wy[b] * wz[c] * inv_ds
                    gw1 = wx[a] * dya[b] * wz[c] * inv_ds
                    gw2 = wx[a] * wy[b] * dza[c] * inv_ds
                    i = bx + a; j = by + b; k = bz + c
                    v0_ = ux[i, j, k]; v1_ = uy[i, j, k]; v2_ = uz[i, j, k]
                    vp[0] += w * v0_; vp[1] += w * v1_; vp[2] += w * v2_
                    G[0, 0] += v0_ * gw0; G[0, 1] += v0_ * gw1; G[0, 2] += v0_ * gw2
                    G[1, 0] += v1_ * gw0; G[1, 1] += v1_ * gw1; G[1, 2] += v1_ * gw2
                    G[2, 0] += v2_ * gw0; G[2, 1] += v2_ * gw1; G[2, 2] += v2_ * gw2
                    s0 = vx0[i, j, k]; s1 = vy0[i, j, k]; s2 = vz0[i, j, k]
                    G0[0, 0] += s0 * gw0; G0[0, 1] += s0 * gw1; G0[0, 2] += s0 * gw2
                    G0[1, 0] += s1 * gw0; G0[1, 1] += s1 * gw1; G0[1, 2] += s1 * gw2
                    G0[2, 0] += s2 * gw0; G0[2, 1] += s2 * gw1; G0[2, 2] += s2 * gw2

        F0 = np.empty((3, 3))
        for a in range(3):
            for b in range(3):
                F0[a, b] = par_F[3 * a + b, n]
        R = np.empty((3, 3)); C = np.empty((3, 3)); P = np.empty((3, 3)); Fv = np.empty((3, 3))
        for which in range(2):
            if which == 0:
                for a in range(3):
                    for b in range(3):
                        acc = 0.0
                        for c in range(3):
                            acc += G[a, c] * F0[c, b]
                        Fv[a, b] = acc
            else:
                for a in range(3):
                    for b in range(3):
                        Fv[a, b] = F0[a, b]
            _polar(F0, R)
            C[0, 0] = Fv[1, 1] * Fv[2, 2] - Fv[2, 1] * Fv[1, 2]
            C[1, 0] = Fv[2, 1] * Fv[0, 2] - Fv[0, 1] * Fv[2, 2]
            C[2, 0] = Fv[0, 1] * Fv[1, 2] - Fv[1, 1] * Fv[0, 2]
            C[0, 1] = Fv[1, 2] * Fv[2, 0] - Fv[2, 2] * Fv[1, 0]
            C[1, 1] = Fv[2, 2] * Fv[0, 0] - Fv[0, 2] * Fv[2, 0]
            C[2, 1] = Fv[0, 2] * Fv[1, 0] - Fv[1, 2] * Fv[0, 0]
            C[0, 2] = Fv[1, 0] * Fv[2, 1] - Fv[2, 0] * Fv[1, 1]
            C[1, 2] = Fv[2, 0] * Fv[0, 1] - Fv[0, 0] * Fv[2, 1]
            C[2, 2] = Fv[0, 0] * Fv[1, 1] - Fv[1, 0] * Fv[0, 1]
            J = Fv[0, 0] * C[0, 0] + Fv[0, 1] * C[0, 1] + Fv[0, 2] * C[0, 2]
            if which == 0:
                cf = np.empty((3, 3))
                cf[0, 0] = F0[1, 1] * F0[2, 2] - F0[2, 1] * F0[1, 2]
                cf[1, 0] = F0[2, 1] * F0[0, 2] - F0[0, 1] * F0[2, 2]
                cf[2, 0] = F0[0, 1] * F0[1, 2] - F0[1, 1] * F0[0, 2]
                cf[0, 1] = F0[1, 2] * F0[2, 0] - F0[2, 2] * F0[1, 0]
                cf[1, 1] = F0[2, 2] * F0[0, 0] - F0[0, 2] * F0[2, 0]
                cf[2, 1] = F0[0, 2] * F0[1, 0] - F0[1, 2] * F0[0, 0]
                cf[0, 2] = F0[1, 0] * F0[2, 1] - F0[2, 0] * F0[1, 1]
                cf[1, 2] = F0[2, 0] * F0[0, 1] - F0[0, 0] * F0[2, 1]
                cf[2, 2] = F0[0, 0] * F0[1, 1] - F0[1, 0] * F0[0, 1]
                cdf = 0.0
                for a in range(3):
                    for b in range(3):
                        cdf += cf[a, b] * Fv[a, b]
                for a in range(3):
                    for b in range(3):
                        P[a, b] = 2.0 * mu * Fv[a, b] + la * cdf * cf[a, b]
            else:
                for a in range(3):
                    for b in range(3):
                        P[a, b] = 2.0 * mu * (Fv[a, b] - R[a, b]) + la * (J - 1.0) * C[a, b]
            for a in range(3):
                for b in range(3):
                    acc = 0.0
                    for c in range(3):
                        acc += P[a, c] * F0[b, c]
                    if which == 0:
                        B[9 * n + 3 * a + b] = p_vol * acc
                    else:
                        B0[9 * n + 3 * a + b] = p_vol * acc
            if which == 0:
                for a in range(3):
                    out_u[a, n] = vp[a]
                    out_p[a, n] = par_p[a, n] + dt * vp[a]
                    for b in range(3):
                        acc = F0[a, b]
                        for c in range(3):
                            acc += dt * G[a, c] * F0[c, b]
                        out_F[3 * a + b, n] = acc


@njit(cache=True, fastmath=False)
def _scatter_force(par_p, ds, B, B0, force, force0):
    inv_ds = 1.0 / ds
    for n in range(par_p.shape[1]):
        gx = par_p[0, n] * inv_ds
        gy = par_p[1, n] * inv_ds
        gz = par_p[2, n] * inv_ds
        bx = int(math.floor(gx - 1.0)); by = int(math.floor(gy - 1.0)); bz = int(math.floor(gz - 1.0))
        tx = gx - bx - 0.5; ty = gy - by - 0.5; tz = gz - bz - 0.5
        wx = (0.5 * (1.5 - tx) ** 2, 0.75 - (tx - 1.0) ** 2, 0.5 * (tx - 0.5) ** 2)
        wy = (0.5 * (1.5 - ty) ** 2, 0.75 - (ty - 1.0) ** 2, 0.5 * (ty - 0.5) ** 2)
        wz = (0.5 * (1.5 - tz) ** 2, 0.75 - (tz - 1.0) ** 2, 0.5 * (tz - 0.5) ** 2)
        dxa = (tx - 1.5, -2.0 * (tx - 1.0), tx - 0.5)
        dya = (ty - 1.5, -2.0 * (ty - 1.0), ty - 0.5)
        dza = (tz - 1.5, -2.0 * (tz - 1.0), tz - 0.5)
        for a in range(3):
            for b in range(3):
                for c in range(3):
                    gw0 = dxa[a] * wy[b] * wz[c] * inv_ds
                    gw1 = wx[a] * dya[b] * wz[c] * inv_ds
                    gw2 = wx[a] * wy[b] * dza[c] * inv_ds
                    i = bx + a; j = by + b; k = bz + c
                    for d in range(3):
                        force[d, i, j, k] += (B[9 * n + 3 * d + 0] * gw0
                                              + B[9 * n + 3 * d + 1] * gw1
                                              + B[9 * n + 3 * d + 2] * gw2)
                        force0[d, i, j, k] += (B0[9 * n + 3 * d + 0] * gw0
                                               + B0[9 * n + 3 * d + 1] * gw1
                                               + B0[9 * n + 3 * d + 2] * gw2)


def _check(par_p, par_u, par_F, out, ds, dt, mu, la, p_mass, p_vol, res):
    o_p, o_u, o_F, ux, uy, uz = out
    rx, ry, rz = res
    pp = par_p.astype(np.float64)
    mass = np.zeros((rx, ry, rz))
    mom = np.zeros((3, rx, ry, rz))
    _scatter_mass_mom(pp, par_u.astype(np.float64), ds, p_mass, mass, mom)
    dof = mass > 0.0
    v0 = np.zeros((3, rx, ry, rz))
    for c in range(3):
        v0[c][dof] = mom[c][dof] / mass[dof]

    n = pp.shape[1]
    B = np.empty(9 * n); B0 = np.empty(9 * n)
    ep = np.empty((3, n)); eu = np.empty((3, n)); eF = np.empty((9, n))
    _per_particle(pp, par_F.astype(np.float64), ux.astype(np.float64), uy.astype(np.float64),
                  uz.astype(np.float64), v0[0], v0[1], v0[2], ds, dt, mu, la, p_vol,
                  B, B0, ep, eu, eF)
    force = np.zeros((3, rx, ry, rz)); force0 = np.zeros((3, rx, ry, rz))
    _scatter_force(pp, ds, B, B0, force, force0)

    v = np.stack([ux, uy, uz]).astype(np.float64)
    r = np.zeros((3, rx, ry, rz)); rhs = np.zeros((3, rx, ry, rz))
    for c in range(3):
        rhs[c][dof] = mass[dof] * v0[c][dof] - dt * force0[c][dof]
        r[c][dof] = rhs[c][dof] - (mass[dof] * v[c][dof] + dt * dt * force[c][dof])
    num = float(np.linalg.norm(r[:, dof]))
    den = float(np.linalg.norm(rhs[:, dof]))
    rel = num / den if den > 0 else num

    def mism(a, b):
        d = float(np.linalg.norm(a.astype(np.float64) - b)); q = float(np.linalg.norm(b))
        return d / q if q > 0 else d
    g2p = max(mism(o_u, eu), mism(o_F, eF), mism(o_p - par_p, ep - pp))
    return rel, g2p


def eval(ref_dir, gen_dir):
    # Timed and checked on both input sets: the ones the agent was given, and
    # hidden ones built by the same generator from different values. Each timed
    # call runs in a fresh process after warm-up calls on the other set, and
    # the output that is checked is the scored call's own.
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "mpm_semi_implicit_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "mpm_semi_implicit_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "mpm_semi_implicit_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "mpm_semi_implicit_gen")
    # Both sets are checked in full, and each check's value and tolerance kept.
    _checks.take()
    ok_pub = _correct(_run, ref_pub, gen_pub)
    public = _checks.take()
    ok_hid = _correct(_hidden, ref_hid, gen_hid)
    hidden = _checks.take()
    return ((gen_ms, ref_ms), ok_pub and ok_hid, (hidden_gen_ms, hidden_ref_ms),
            {"public": public, "hidden": hidden})


def _correct(drv, ref_out, gen_out):
    """Whether gen_out is correct for the inputs driver drv builds; ref_out is
    the reference's output on the same inputs."""

    if not all(np.all(np.isfinite(a)) for a in gen_out):
        return False

    par_p, par_u, par_F = drv.init_particles(*drv._RES, drv._LEN_Y, seed=drv._SEED)
    mu, la, p_mass, p_vol, dt = drv.material()
    ds = drv._LEN_Y / drv._RES[1]
    rel, g2p = _check(par_p, par_u, par_F, gen_out, ds, dt, mu, la, p_mass, p_vol, drv._RES)
    ok = _checks.check("rel",
                       rel, _RESIDUAL_SLACK * drv._TOL) and _checks.check("g2p", g2p,
                       _TOL_G2P)
    return bool(ok)
