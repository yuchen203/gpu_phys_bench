"""Time a compiled module so that no call can profit from an earlier one.

    ms, outputs = run(driver, other, folder, name)

`driver` and `other` are a benchmark's two input drivers (run_<test>.py and
hidden_run_<test>.py, in either order), already imported. Each of the
driver's _ITERS timed calls runs in a fresh process: the process loads the
module, makes the driver's _WARMUP warm-up calls on `other`'s inputs --
same shapes, different values -- and then one timed call on `driver`'s. So
nothing a call leaves behind (a static buffer, a cached answer keyed on its
inputs) is there for a timed call to reuse: the process is new, and what it
saw before was a different input.

Returns the fastest timed call's time and the outputs of that same call, so
the output that gets checked is the one that was scored.

Each call is the driver's own run() with _WARMUP = 0 and _ITERS = 1, so the
module is built, fed, executed and read back exactly as in a local run. The
inputs are generated once, here, and handed to the children as pickles.

GSB_TIMING_REPS and GSB_TIMING_WARMUP override the counts, for testing only.
"""
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

_CHILD = r'''
import importlib.util, os, pickle, sys

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

(drv_name, drv_path, oth_name, oth_path, folder, name, warmup,
 drv_inputs, oth_inputs, out_path) = sys.argv[1:11]
# the public driver first: the hidden one executes its source and shares its numba cache
mods = {}
for n, p in sorted([(drv_name, drv_path), (oth_name, oth_path)],
                   key=lambda np_: np_[0].startswith("hidden_")):
    mods[n] = load(n, p)
for n, pkl in ((drv_name, drv_inputs), (oth_name, oth_inputs)):
    with open(pkl, "rb") as f:
        inputs = pickle.load(f)
    mods[n]._inputs = lambda inputs=inputs: inputs
    mods[n]._WARMUP, mods[n]._ITERS = 0, 1
for _ in range(int(warmup)):
    mods[oth_name].run(folder, name)
ms, out = mods[drv_name].run(folder, name)
with open(out_path, "wb") as f:
    pickle.dump((ms, out), f, protocol=pickle.HIGHEST_PROTOCOL)
'''


def run(driver, other, folder, name):
    reps = int(os.environ.get("GSB_TIMING_REPS", driver._ITERS))
    warmup = int(os.environ.get("GSB_TIMING_WARMUP", driver._WARMUP))
    tmp = tempfile.mkdtemp(prefix="gsb_timing_")
    try:
        paths = {}
        for mod in (driver, other):
            paths[mod.__name__] = os.path.join(tmp, mod.__name__ + ".pkl")
            with open(paths[mod.__name__], "wb") as f:
                pickle.dump(mod._inputs(), f, protocol=pickle.HIGHEST_PROTOCOL)
        best = None
        for rep in range(reps):
            out_path = os.path.join(tmp, f"out{rep}.pkl")
            p = subprocess.run(
                [sys.executable, "-c", _CHILD,
                 driver.__name__, os.path.abspath(driver.__file__),
                 other.__name__, os.path.abspath(other.__file__),
                 folder, name, str(warmup),
                 paths[driver.__name__], paths[other.__name__], out_path],
                capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"timed call {rep + 1} of {name} failed:\n"
                                   + (p.stderr or p.stdout)[-3000:])
            with open(out_path, "rb") as f:
                ms, out = pickle.load(f)
            os.remove(out_path)
            if best is None or ms < best[0]:
                best = (ms, out)
        return best
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
