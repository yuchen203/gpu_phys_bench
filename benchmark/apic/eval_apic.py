"""Reference-vs-generated comparison for the `apic` benchmark.

Builds on run_apic.py, which owns the inputs and the single-module driver,
so both sides of the comparison go through exactly the same code path.

    python script/eval_single_harness.py --test apic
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


_run = _load_sibling("run_apic")
_hidden = _load_sibling("hidden_run_apic")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")

_TOL = 3e-3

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
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "apic_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "apic_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "apic_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "apic_gen")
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
    (r_p, r_u, r_c) = ref_out
    (g_p, g_u, g_c) = gen_out
    par_p, par_u, _ = drv._inputs()

    ok = bool(np.isfinite(g_p).all() and np.isfinite(g_u).all() and np.isfinite(g_c).all())
    if ok:
        errors = [rel_l2(g_u[c] - par_u[c], r_u[c] - par_u[c]) for c in range(3)]
        for c in range(3):
            drift = par_p[c].astype(np.float64)
            drift += np.float64(drv._DT) * par_u[c].astype(np.float64)
            errors.append(rel_l2(g_p[c].astype(np.float64) - drift,
                                 r_p[c].astype(np.float64) - drift))
        errors += [rel_l2(g_c[r, d], r_c[r, d]) for r in range(3) for d in range(3)]
        ok = all(_checks.check("field", e, _TOL) for e in errors)
    return bool(bool(ok))
