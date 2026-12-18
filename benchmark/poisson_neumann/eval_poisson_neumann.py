"""Reference-vs-generated comparison for the `poisson_neumann` benchmark.

Builds on run_poisson_neumann.py, which owns the inputs and the single-module
driver, so both sides go through exactly the same code path.

    python script/eval_single_harness.py --test poisson_neumann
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


_run = _load_sibling("run_poisson_neumann")
_hidden = _load_sibling("hidden_run_poisson_neumann")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")

TIME_LIMIT_MIN = 30

_MEAN_TOL = 1e-4


def residual(a_diag, a_x, a_y, a_z, is_dof, x, b):
    ax = np.empty_like(b)
    _hidden._apply_a(a_diag, a_x, a_y, a_z, is_dof, x, ax)
    ax64, b64 = ax.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(b64)
    diff = np.linalg.norm(ax64 - b64)
    return diff / denom if denom > 0 else diff


def mean_offset(is_dof, x):
    xa = x[is_dof].astype(np.float64)
    if xa.size == 0:
        return 0.0
    rms = np.sqrt(np.mean(xa * xa))
    return abs(xa.mean()) / rms if rms > 0 else abs(xa.mean())


def eval(ref_dir, gen_dir):
    # Timed and checked on both input sets: the ones the agent was given, and
    # hidden ones built by the same generator from different values. Each timed
    # call runs in a fresh process after warm-up calls on the other set, and
    # the output that is checked is the scored call's own.
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "poisson_neumann_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "poisson_neumann_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "poisson_neumann_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "poisson_neumann_gen")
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
    x = gen_out

    a_diag, a_x, a_y, a_z, b, is_dof = drv._inputs()
    converged = _checks.check("residual(a_diag)",
                              residual(a_diag, a_x, a_y, a_z, is_dof, x, b),
                              drv._TOL)
    centered = _checks.check("mean_offset(is_dof)", mean_offset(is_dof, x), _MEAN_TOL)
    zeroed = bool(np.all(x[~is_dof] == 0.0))
    return bool(converged and centered and zeroed)
