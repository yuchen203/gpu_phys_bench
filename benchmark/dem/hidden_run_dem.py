"""Hidden inputs for the pybind11 + CUDA `dem` benchmark -- the ones
eval_dem.py checks correctness on.

run_dem.py is copied into the agent's working folder, so an implementation
can be tuned to, or fitted to, exactly the inputs it builds. This module builds
a different set from the same generator: the same shapes, dtypes and parameter
names, different values. It lives only in benchmark/dem/, which the sandbox
makes unreadable, so no agent sees it.

It is run_dem.py executed afresh with the constants in _HIDDEN replaced, so
it exposes the same names -- run(), _inputs() and the rest -- and drives a
module through exactly the same code and timing protocol. Only constants read
at call time by plain Python may be replaced: a numba function freezes the
globals it reads when it compiles, and shares its on-disk cache with the public
driver, so a replacement it reads would be silently ignored. _apply() refuses
one.
"""
import importlib.util
import os
import sys

# Every generation constant that is free to move, moved: a new seed for the
# per-grain draws and the shuffle -- large, because _fill_pack draws grain c at
# 7 * seed + c, so a small new seed would hand every grain a neighbour's public
# draws; less jitter, which the pack's comments say is what keeps contacts off
# the cutoff; radii a little more spread; a stronger shear; a stronger spin and
# a slightly weaker per-grain velocity, the latter keeping the push-only clamp
# firing about as often as in the public pack. Measured, public / hidden:
# coordination 4.73 / 4.77, clamp 7.50 / 7.40 per cent of contacts, and no
# directed contact with an overlap under 1e-7 in either. What stays is what the
# rest of the setup is calibrated against -- the lattice (so the grain count),
# the spacing, the contact law, the material and the timestep; params() is
# unchanged.
_HIDDEN = dict(
    _SEED=31415926,
    _JITTER=0.10,
    _R_LO=0.485,
    _R_HI=0.605,
    _SHEAR=0.013,
    _VRAND=0.45,
    _WRAND=0.72,
)


def _apply(overrides):
    """Replace module constants, refusing any a numba function reads."""
    g = globals()
    jitted = {k: v for k, v in g.items() if hasattr(v, "py_func")}
    for name, value in overrides.items():
        if name not in g:
            raise NameError("%s defines no %s to replace"
                            % (os.path.basename(_PUBLIC), name))
        for fname, fn in jitted.items():
            if name in fn.py_func.__code__.co_names:
                raise RuntimeError(
                    "%s is read by the numba function %s, which freezes it at "
                    "compile time -- replacing it here would be ignored"
                    % (name, fname))
        g[name] = value


_PUBLIC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "run_dem.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_dem"
if _PUBLIC_NAME not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_PUBLIC_NAME, _PUBLIC)
    _public = importlib.util.module_from_spec(_spec)
    sys.modules[_PUBLIC_NAME] = _public
    _spec.loader.exec_module(_public)

_DOC = __doc__
with open(_PUBLIC) as _f:
    exec(compile(_f.read(), _PUBLIC, "exec"), globals())
__doc__ = _DOC  # the public driver's docstring came in with the rest
_apply(_HIDDEN)
