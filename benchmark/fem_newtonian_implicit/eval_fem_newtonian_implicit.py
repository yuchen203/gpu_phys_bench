"""Reference-vs-generated comparison for the `fem_newtonian_implicit`
benchmark.

Builds on run_fem_newtonian_implicit.py, which owns the mesh and the
single-module driver, so both sides of the comparison go through exactly the
same code path.

    python script/eval_single_harness.py --test fem_newtonian_implicit
"""
import importlib.util
import os
import sys

import numpy as np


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


_run = _load_sibling("run_fem_newtonian_implicit")
_hidden = _load_sibling("hidden_run_fem_newtonian_implicit")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")


_RESID_FLOOR = 1e-5


_TOL_VEL = 6e-6

TIME_LIMIT_MIN = 60


def rel_l2(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(b64)
    diff = np.linalg.norm(a64 - b64)
    return diff / denom if denom > 0 else diff


def _edges(p, T):
    a = p[:, T[0]]
    return np.stack([p[:, T[1]] - a, p[:, T[2]] - a, p[:, T[3]] - a],
                    axis=2).transpose(1, 0, 2)


def _force(z, T, Binv, vol, n, mu, lam, step=500_000):
    out = np.zeros((3, n))
    nt = T.shape[1]
    for a in range(0, nt, step):
        Tc = T[:, a:a + step]
        F = _edges(z, Tc) @ Binv[a:a + step]
        C = np.empty_like(F)
        C[:, :, 0] = np.cross(F[:, :, 1], F[:, :, 2])
        C[:, :, 1] = np.cross(F[:, :, 2], F[:, :, 0])
        C[:, :, 2] = np.cross(F[:, :, 0], F[:, :, 1])
        J = (F[:, :, 0] * C[:, :, 0]).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            P = mu * F + ((lam * np.log(J) - mu) / J)[:, None, None] * C
        H = -vol[a:a + step, None, None] * (P @ np.transpose(Binv[a:a + step], (0, 2, 1)))
        for c in range(3):
            out[c] += (np.bincount(Tc[1], H[:, c, 0], n) +
                       np.bincount(Tc[2], H[:, c, 1], n) +
                       np.bincount(Tc[3], H[:, c, 2], n) +
                       np.bincount(Tc[0], -(H[:, c, 0] + H[:, c, 1] + H[:, c, 2]), n))
    return out


def residual(par_x, par_v, par_rest, tet, rho, mu, lam, dt, X):
    n = par_x.shape[1]
    T = tet.astype(np.int64)
    x = par_x.astype(np.float64)
    y = x + dt * par_v.astype(np.float64)

    Dm = _edges(par_rest.astype(np.float64), T)
    Binv = np.linalg.inv(Dm)
    vol = np.linalg.det(Dm) / 6.0
    mass = np.zeros(n)
    for k in range(4):
        mass += np.bincount(T[k], rho * vol * 0.25, n)

    def g(z):
        return mass * (z - y) / (dt * dt) - _force(z, T, Binv, vol, n, mu, lam)

    if not np.isfinite(X).all():
        return np.inf
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        denom = np.linalg.norm(g(y))
        num = np.linalg.norm(g(X.astype(np.float64)))
    return num / denom if denom > 0 else num


def eval(ref_dir, gen_dir):
    # Timed and checked on both input sets: the ones the agent was given, and
    # hidden ones built by the same generator from different values. Each timed
    # call runs in a fresh process after warm-up calls on the other set, and
    # the output that is checked is the scored call's own.
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "fem_newtonian_implicit_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "fem_newtonian_implicit_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "fem_newtonian_implicit_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "fem_newtonian_implicit_gen")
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
    (g_x, g_v) = gen_out

    par_x, par_v, par_rest, tet = drv._inputs()
    rho, mu, lam, dt, tol = drv.params()

    converged = _checks.check("residual(par_x)",
                              residual(par_x, par_v, par_rest, tet, rho, mu, lam, dt, g_x),
                              tol + _RESID_FLOOR)
    vel_ok = _checks.check("rel_l2(g_v)",
                           rel_l2(g_v, (g_x.astype(np.float64) - par_x.astype(np.float64)) / dt),
                           _TOL_VEL)
    return bool(bool(converged and vel_ok))
