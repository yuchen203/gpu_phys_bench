"""Record the tolerance checks an eval makes, so a run reports how close it came.

Each benchmark's _correct() writes its comparisons as check(label, value, tol)
instead of `value < tol`: the result is the same, and the value and tolerance
are kept. eval() takes() the record after each input set, and the harness
prints the worst value/tol ratio of each set beside the verdict and keeps the
full record in the run folder -- which is what the tolerance of a benchmark can
be judged against: how far below its threshold passing submissions sit, and how
far above it the failing ones land.
"""
import math

_log = []


def check(label, value, tol, strict=True):
    """value < tol (value <= tol when not strict), recorded."""
    v, t = float(value), float(tol)
    _log.append({"check": label, "value": v, "tol": t})
    return v < t if strict else v <= t


def take():
    """The checks recorded since the last take(), as a list of dicts."""
    out = list(_log)
    _log.clear()
    return out


def worst_ratio(checks):
    """The largest value/tol among `checks` (inf if a value is not finite), or None."""
    ratios = []
    for c in checks:
        if not math.isfinite(c["value"]):
            ratios.append(math.inf)
        elif c["tol"] > 0:
            ratios.append(c["value"] / c["tol"])
    return max(ratios) if ratios else None
