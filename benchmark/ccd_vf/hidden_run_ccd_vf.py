"""Hidden inputs for the pybind11 + CUDA `ccd_vf` benchmark -- the ones
eval_ccd_vf.py checks correctness on.

run_ccd_vf.py is copied into the agent's working folder, so an
implementation can be tuned to, or fitted to, exactly the inputs it builds.
This module builds a different set from the same generator: the same shapes,
dtypes and parameter names, different values. It lives only in
benchmark/ccd_vf/, which the sandbox makes unreadable, so no agent sees it.

It is run_ccd_vf.py executed afresh with the constants in _HIDDEN replaced,
so it exposes the same names -- run(), _inputs() and the rest -- and drives a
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
# per-vertex jitter, and slightly less of it; a new wave phase step between
# sheets, a different wavenumber and a shallower or deeper waviness, a new in-
# plane offset (still not a simple fraction of the spacing -- no vertex over a
# vertex, edge midpoint or centroid of another sheet) and a new period of the
# drive, so a different part of the cloth interpenetrates. What stays is what
# the query's regime rests on -- the lattice and the layer count (so the vertex
# and face counts and the triangulation), the spacing, the gap and the drive
# amplitude that make neighbouring sheets cross rather than merely approach,
# and the swirl, left off as in the public mesh.
_HIDDEN = dict(
    _SEED=9043,
    _OFFSET=0.43,
    _WAVE=0.15,
    _WAVEPER=2.5,
    _PHASE=1.45,
    _DRIVEPER=1.6,
    _JITTER=0.05,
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
                       "run_ccd_vf.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_ccd_vf"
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
