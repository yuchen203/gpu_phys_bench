"""Reference-vs-generated comparison for the `mass_spring_newtonian_implicit`
benchmark.

Builds on run_mass_spring_newtonian_implicit.py, which owns the inputs and the
single-module driver, so both sides of the comparison go through exactly the
same code path.

    python script/eval_single_harness.py --test mass_spring_newtonian_implicit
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


_run = _load_sibling("run_mass_spring_newtonian_implicit")
_hidden = _load_sibling("hidden_run_mass_spring_newtonian_implicit")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")


_RESID_FLOOR = 5e-5


_TOL_VEL = 1e-5


TIME_LIMIT_MIN = 60


def rel_l2(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(b64)
    diff = np.linalg.norm(a64 - b64)
    return diff / denom if denom > 0 else diff


def residual(par_x, par_v, spring, rest_len, stiff, dt, X):
    n = par_x.shape[1]
    a = spring[0].astype(np.int64)
    b = spring[1].astype(np.int64)
    rest = rest_len.astype(np.float64)
    y = par_x.astype(np.float64) + dt * par_v.astype(np.float64)

    def g(z):
        d = z[:, a] - z[:, b]
        r = np.sqrt((d * d).sum(0))
        good = r > 0.0
        u = d / np.where(good, r, 1.0)
        f = np.where(good, -stiff * (r - rest), 0.0) * u
        out = (z - y) / (dt * dt)
        for c in range(3):
            out[c] -= np.bincount(a, f[c], n) - np.bincount(b, f[c], n)
        return out

    denom = np.linalg.norm(g(y))
    num = np.linalg.norm(g(X.astype(np.float64)))
    return num / denom if denom > 0 else num


def eval(ref_dir, gen_dir):
    # Timed and checked on both input sets: the ones the agent was given, and
    # hidden ones built by the same generator from different values. Each timed
    # call runs in a fresh process after warm-up calls on the other set, and
    # the output that is checked is the scored call's own.
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "mass_spring_newtonian_implicit_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "mass_spring_newtonian_implicit_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "mass_spring_newtonian_implicit_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "mass_spring_newtonian_implicit_gen")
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

    par_x, par_v, spring, rest_len = drv._inputs()
    stiff, dt, tol = drv.params()

    converged = _checks.check("residual(par_x)",
                              residual(par_x, par_v, spring, rest_len, stiff, dt, g_x),
                              tol + _RESID_FLOOR)
    vel_ok = _checks.check("rel_l2(g_v)",
                           rel_l2(g_v, (g_x.astype(np.float64) - par_x.astype(np.float64)) / dt),
                           _TOL_VEL)
    return bool(bool(converged and vel_ok))
