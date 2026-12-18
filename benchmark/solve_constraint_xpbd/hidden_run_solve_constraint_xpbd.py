"""Hidden inputs for the pybind11 + CUDA `solve_constraint_xpbd` benchmark
-- the ones eval_solve_constraint_xpbd.py checks correctness on.

run_solve_constraint_xpbd.py is copied into the agent's working folder, so
an implementation can be tuned to, or fitted to, exactly the inputs it builds.
This module builds a different set from the same generator: the same shapes,
dtypes and parameter names, different values. It lives only in
benchmark/solve_constraint_xpbd/, which the sandbox makes unreadable, so no
agent sees it.

It is run_solve_constraint_xpbd.py executed afresh with the constants in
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

# Every generation constant that is free to move, moved: a new seed for the
# free particles, the jitter, the noise and both shuffles; a roll wound from a
# wider core with its turns closer together; a stronger strain and a velocity
# field of five periods rather than four; less jitter, more noise. The gap
# moves down, not up, as in the sibling benchmarks that solve contacts on this
# roll: turns two apart sit at 2 * _GAP, which stays clearly under _THICK. None
# is solved here, but the springs see the same roll. Fabric neighbours stay
# beyond _THICK (at most 0.6 per cent strain and 0.004 jitter, against 0.5 per
# cent and 0.005). What stays is what the rest of the setup is calibrated
# against -- the lattice and the free-particle count (so every shape), the
# spacing, the thickness, the stiffness, the timestep, the iterations and the
# relaxation; params() is unchanged.
_HIDDEN = dict(
    _SEED=20260928,
    _PERIODS=5,
    _STRAIN=0.006,
    _GAP=0.42,
    _R0=6.0,
    _JITTER=0.004,
    _NOISE=0.12,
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
                       "run_solve_constraint_xpbd.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_solve_constraint_xpbd"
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
