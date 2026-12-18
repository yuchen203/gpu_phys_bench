"""Hidden inputs for the pybind11 + CUDA `surface_tension_sdf` benchmark --
the ones eval_surface_tension_sdf.py checks correctness on.

run_surface_tension_sdf.py is copied into the agent's working folder, so an
implementation can be tuned to, or fitted to, exactly the inputs it builds.
This module builds a different set from the same generator: the same shapes,
dtypes and parameter names, different values. It lives only in
benchmark/surface_tension_sdf/, which the sandbox makes unreadable, so no
agent sees it.

It is run_surface_tension_sdf.py executed afresh with the constants in
_HIDDEN replaced, so it exposes the same names -- run(), _inputs() and the rest
-- and drives a module through exactly the same code and timing protocol. Only
constants read at call time by plain Python may be replaced: a numba function
freezes the globals it reads when it compiles, and shares its on-disk cache
with the public driver, so a replacement it reads would be silently ignored.
_apply() refuses one.
"""
import importlib.util
import os
import sys

# There is no seed here: the field is one tilted ellipsoid, so its placement is
# all there is to move. A new centre, off the middle of the cube on every axis;
# new semi-axes, a different ordering of long and short, at a slightly smaller
# aspect ratio (1.48 against 1.6), where the implicit-function distance is at
# least as close to a true one; and a new tilt, with no principal axis near a
# grid axis. The surface stays at least 0.16 from every face, far clear of the
# boundary and the band. What stays is the grid, the domain length, the band
# and sigma, so params() is unchanged.
_HIDDEN = dict(
    _CENTRE=(0.47, 0.53, 0.51),
    _RADII=(0.24, 0.31, 0.21),
    _EULER=(0.52, 0.29, 0.81),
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
                       "run_surface_tension_sdf.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_surface_tension_sdf"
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
