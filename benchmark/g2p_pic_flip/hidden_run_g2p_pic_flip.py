"""Hidden inputs for the pybind11 + CUDA `g2p_pic_flip` benchmark -- the
ones eval_g2p_pic_flip.py checks correctness on.

run_g2p_pic_flip.py is copied into the agent's working folder, so an
implementation can be tuned to, or fitted to, exactly the inputs it builds.
This module builds a different set from the same generator: the same shapes,
dtypes and parameter names, different values. It lives only in
benchmark/g2p_pic_flip/, which the sandbox makes unreadable, so no agent
sees it.

It is run_g2p_pic_flip.py executed afresh with the constants in _HIDDEN
replaced, so it exposes the same names -- run(), _inputs() and the rest -- and
drives a module through exactly the same code and timing protocol. Only
constants read at call time by plain Python may be replaced: a numba function
freezes the globals it reads when it compiles, and shares its on-disk cache
with the public driver, so a replacement it reads would be silently ignored.
_apply() refuses one.
"""
import importlib.util
import os
import sys

# Every generation constant that is free to move, moved: new seeds for the
# particles (jitter, shuffle, carried velocities) and for the two grids, and a
# wider jitter margin. What stays is what fixes the shapes -- _RES, _PER_CELL,
# _FILL_DIV_X -- and the blend alpha, a physical parameter of the update. The
# kept particle count still moves by a few hundred out of ~33M: which boundary-
# cell particles fall within half a cell of the wall depends on the draw.
_HIDDEN = dict(
    _SEED=20260923,
    _GRID_SEED=20260924,
    _EPS=0.015,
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
                       "run_g2p_pic_flip.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_g2p_pic_flip"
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
