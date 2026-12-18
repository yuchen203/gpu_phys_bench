"""Hidden inputs for the pybind11 + CUDA `particle_sdf` benchmark -- the
ones eval_particle_sdf.py checks correctness on.

run_particle_sdf.py is copied into the agent's working folder, so an
implementation can be tuned to, or fitted to, exactly the inputs it builds.
This module builds a different set from the same generator: the same shapes,
dtypes and parameter names, different values. It lives only in
benchmark/particle_sdf/, which the sandbox makes unreadable, so no agent
sees it.

It is run_particle_sdf.py executed afresh with the constants in _HIDDEN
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

# Little here is free to move: the ball is centred in the domain by the
# generator itself, and its radius in cells decides the particle count, which
# is a shape. So the seed moves -- every particle lands somewhere new in its
# cell -- and the domain is resized with the radius in step, which keeps the
# ball at 64 cells and so the count, but puts ds at 1/320 rather than 1/256: an
# implementation that took len_y or ds from the public run instead of its
# inputs no longer lines up. 0.8 rather than a power of two, so the positions
# are not a bit-for-bit rescaling of the public ones, while res_y / len_y = 320
# is still exact. What stays is the resolution (the output's shape) and the
# per-cell count.
_HIDDEN = dict(
    _SEED=20260930,
    _LEN_Y=0.8,
    _RADIUS=0.2,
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
                       "run_particle_sdf.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_particle_sdf"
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
