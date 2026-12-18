"""Reference-vs-generated comparison for the `ccd_vf` benchmark.

Builds on run_ccd_vf.py, which owns the inputs and the single-module driver, so
both sides of the comparison go through exactly the same code path.

    python script/eval_single_harness.py --test ccd_vf
"""
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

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


_run = _load_sibling("run_ccd_vf")
_hidden = _load_sibling("hidden_run_ccd_vf")
_timed = _load_script("isolated_timing")
_checks = _load_script("eval_checks")


_TOL = 1e-4

TIME_LIMIT_MIN = 30

# Per-entry bounds: the time of impact can only decrease as the inside test is
# loosened, so the reference with that test loosened and tightened by _BOUND
# (set_inside_margin) brackets every entry. A missed or late impact falls
# outside its bracket; a crossing on the triangle's or edge's boundary does
# not. _SLACK allows for rounding in t.
_BOUND = 1e-4
_SLACK = 1e-5

# One untimed reference run with set_inside_margin(value), in a fresh process.
_BOUND_CHILD = r'''
import importlib.util, pickle, sys, types

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

(drv_name, drv_path, oth_name, oth_path, folder, name, value,
 inputs_pkl, out_path) = sys.argv[1:10]
value = float(value)
mods = {}  # public driver first: the hidden one shares its numba cache
for n, p in sorted([(drv_name, drv_path), (oth_name, oth_path)],
                   key=lambda np_: np_[0].startswith("hidden_")):
    mods[n] = load(n, p)
drv = mods[drv_name]
with open(inputs_pkl, "rb") as f:
    inputs = pickle.load(f)
drv._inputs = lambda: inputs
drv._WARMUP, drv._ITERS = 0, 1
if value != 0.0:
    load_ext = drv._load_ext
    def _load_ext(folder, name):
        mod = load_ext(folder, name)
        def make():
            obj = mod.CcdVf()
            obj.set_inside_margin(value)
            return obj
        return types.SimpleNamespace(CcdVf=make)
    drv._load_ext = _load_ext
_, out = drv.run(folder, name)
with open(out_path, "wb") as f:
    pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
'''


def _bounds(drv, other, ref_dir):
    """(lo, hi) per entry on drv's inputs."""
    tmp = tempfile.mkdtemp(prefix="gsb_bounds_")
    try:
        inputs_pkl = os.path.join(tmp, "inputs.pkl")
        with open(inputs_pkl, "wb") as f:
            pickle.dump(drv._inputs(), f, protocol=pickle.HIGHEST_PROTOCOL)
        res = []
        for value in (_BOUND, -_BOUND):
            out_path = os.path.join(tmp, "out.pkl")
            p = subprocess.run(
                [sys.executable, "-c", _BOUND_CHILD,
                 drv.__name__, os.path.abspath(drv.__file__),
                 other.__name__, os.path.abspath(other.__file__),
                 ref_dir, "ccd_vf_ref", repr(value), inputs_pkl, out_path],
                capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"bound run of ccd_vf_ref ({value}) failed:\n"
                                   + (p.stderr or p.stdout)[-3000:])
            with open(out_path, "rb") as f:
                res.append(pickle.load(f))
        return tuple(res)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _outside(gen, lo, hi):
    """Number of entries of gen outside [lo - _SLACK, hi + _SLACK]."""
    g = np.asarray(gen, dtype=np.float64)
    inside = (g >= np.asarray(lo, np.float64) - _SLACK) & (g <= np.asarray(hi, np.float64) + _SLACK)
    return int(np.count_nonzero(~inside))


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
    ref_ms, ref_pub = _timed.run(_run, _hidden, ref_dir, "ccd_vf_ref")
    gen_ms, gen_pub = _timed.run(_run, _hidden, gen_dir, "ccd_vf_gen")
    hidden_ref_ms, ref_hid = _timed.run(_hidden, _run, ref_dir, "ccd_vf_ref")
    hidden_gen_ms, gen_hid = _timed.run(_hidden, _run, gen_dir, "ccd_vf_gen")
    # Per-entry bounds, from untimed reference reruns.
    bnd_pub = _bounds(_run, _hidden, ref_dir)
    bnd_hid = _bounds(_hidden, _run, ref_dir)
    # Both sets are checked in full, and each check's value and tolerance kept.
    _checks.take()
    ok_pub = _correct(_run, ref_pub, gen_pub, bnd_pub)
    public = _checks.take()
    ok_hid = _correct(_hidden, ref_hid, gen_hid, bnd_hid)
    hidden = _checks.take()
    return ((gen_ms, ref_ms), ok_pub and ok_hid, (hidden_gen_ms, hidden_ref_ms),
            {"public": public, "hidden": hidden})


def _correct(drv, ref_out, gen_out, bnd):
    """Whether gen_out is correct for the inputs driver drv builds; ref_out is
    the reference's output on the same inputs."""
    r_toi = ref_out
    g_toi = gen_out

    ok = bool(np.isfinite(g_toi).all())
    if ok:
        ok = _checks.check("rel_l2(g_toi - 1.0)",
                           rel_l2(g_toi.astype(np.float64) - 1.0, r_toi.astype(np.float64) - 1.0),
                           _TOL)
    if ok:
        ok = _checks.check("entries outside inside-margin bounds", _outside(g_toi, *bnd), 1)
    return bool(bool(ok))
