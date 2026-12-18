"""Reference-vs-generated comparison for the `mass_spring_explicit` benchmark.

Builds on run_mass_spring_explicit.py, which owns the inputs and the
single-module driver, so both sides of the comparison go through exactly the
same code path.

    python script/eval_single_harness.py --test mass_spring_explicit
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


_run = _load_sibling("run_mass_spring_explicit")
_hidden = _load_sibling("hidden_run_mass_spring_explicit")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")

_TOL_X = 1e-6


_TOL_V = 5e-5


TIME_LIMIT_MIN = 60


def rel_l2(a, b):
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    denom = np.linalg.norm(b64)
    diff = np.linalg.norm(a64 - b64)
    return diff / denom if denom > 0 else diff


def eval(ref_dir, gen_dir):
    # Timed and checked on both input sets: the ones the agent was given, and
    # hidden ones built by the same generator from different values. Each timed
    # call runs in a fresh process after warm-up calls on the other set, and
    # the output that is checked is the scored call's own.
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "mass_spring_explicit_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "mass_spring_explicit_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "mass_spring_explicit_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "mass_spring_explicit_gen")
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
    (r_x, r_v) = ref_out
    (g_x, g_v) = gen_out

    ok = _checks.check("rel_l2(g_x)",
                       rel_l2(g_x, r_x), _TOL_X) and _checks.check("rel_l2(g_v)", rel_l2(g_v, r_v),
                       _TOL_V)
    return bool(ok)
