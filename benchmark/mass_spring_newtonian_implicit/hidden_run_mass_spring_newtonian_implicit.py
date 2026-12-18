"""Hidden inputs for the pybind11 + CUDA `mass_spring_newtonian_implicit`
benchmark -- the ones eval_mass_spring_newtonian_implicit.py checks
correctness on.

run_mass_spring_newtonian_implicit.py is copied into the agent's working
folder, so an implementation can be tuned to, or fitted to, exactly the inputs
it builds. This module builds a different set from the same generator: the same
shapes, dtypes and parameter names, different values. It lives only in
benchmark/mass_spring_newtonian_implicit/, which the sandbox makes
unreadable, so no agent sees it.

It is run_mass_spring_newtonian_implicit.py executed afresh with the
constants in _HIDDEN replaced, so it exposes the same names -- run(), _inputs()
and the rest -- and drives a module through exactly the same code and timing
protocol. Only constants read at call time by plain Python may be replaced: a
numba function freezes the globals it reads when it compiles, and shares its
on-disk cache with the public driver, so a replacement it reads would be
silently ignored. _apply() refuses one.
"""
import importlib.util
import os
import sys

# Every generation constant that is free to move, moved: a new seed for the
# free particles, the jitter, the velocity noise and both shuffles; three
# periods of the deformation and velocity fields across the box rather than
# four; a little more jitter and velocity noise. What stays is what the rest of
# the setup is calibrated against -- the lattice, the spacing and the free-
# particle count (so the particle and spring counts), and the peak strain and
# velocity amplitude, scaled down so the step keeps a single nearby minimum.
# Three periods rather than more, because fewer periods at the same strain
# lower the velocity gradient, moving away from that limit rather than toward
# it. The stiffness, the implicit ratio and the tolerance stay too, so params()
# is unchanged.
_HIDDEN = dict(
    _SEED=7717,
    _PERIODS=3,
    _JITTER=0.006,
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
                       "run_mass_spring_newtonian_implicit.py")
# numba's on-disk cache is shared with the public driver, and a cached function
# names the module that compiled it -- so the public driver must be importable
# here even when this module is loaded on its own.
_PUBLIC_NAME = "run_mass_spring_newtonian_implicit"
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
