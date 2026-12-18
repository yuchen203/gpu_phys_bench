"""Rebuild a benchmark's reference kernel from scratch.

Usage:
    python script/build_ref.py --test <test_name>
    python script/build_ref.py --all

Each build runs in benchmark/<test_name>/ref/, which holds the reference's
<test_name>_ref.cu and its xmake.lua. Everything the last build left there is
removed first -- the .so, xmake's build/ scratch and its .xmake/ config cache --
so the compiler is re-run rather than asked whether anything changed. That is
the point of the script: xmake decides for itself when a rebuild is needed, and
what it cannot see is a new GPU, a moved CUDA toolkit or a different Python, any
of which leave a stale .so that loads and runs and is wrong.

--all builds every benchmark that has a ref/xmake.lua, in name order, and does
not stop at the first failure: a broken build is reported, and the rest are
still built. The exit status is non-zero if any of them failed. Finding
nothing to build is an error rather than an empty success.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BENCH_ROOT = os.path.join(_REPO_ROOT, "benchmark")


def _ref_dir(test_name):
    """benchmark/<test_name>/ref/, or None if it holds no build."""
    d = os.path.join(_BENCH_ROOT, test_name, "ref")
    return d if os.path.isfile(os.path.join(d, "xmake.lua")) else None


def _all_tests():
    """Every benchmark with a reference to build, in name order."""
    if not os.path.isdir(_BENCH_ROOT):
        sys.exit(f"no benchmark directory: {_BENCH_ROOT}")
    return sorted(n for n in os.listdir(_BENCH_ROOT) if _ref_dir(n))


def _clean(ref_dir, so_name):
    """Remove what a previous build left in `ref_dir`.

    The .so is the artifact, build/ is xmake's scratch (its own after_build
    already removes it, so this only matters after a build that failed part
    way), and .xmake/ is the config cache that would otherwise let xmake skip
    the detection this script exists to redo."""
    removed = []
    for name in (so_name, "build", ".xmake"):
        path = os.path.join(ref_dir, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
            removed.append(name + "/")
        elif os.path.exists(path):
            os.remove(path)
            removed.append(name)
    return removed


def build(test_name, verbose):
    """Clean and rebuild one reference. Returns None on success, else why not.

    xmake's output is captured and shown only when the build fails, so --all
    over fifty benchmarks reports one line each rather than fifty compiler
    transcripts; --verbose streams it instead."""
    ref_dir = _ref_dir(test_name)
    if ref_dir is None:
        return f"no reference build in benchmark/{test_name}/ref/"

    so_name = test_name + "_ref.so"
    source = os.path.join(ref_dir, test_name + "_ref.cu")
    if not os.path.isfile(source):
        return f"source not found: {source}"

    removed = _clean(ref_dir, so_name)
    print(f"{test_name}: cleaned {', '.join(removed) if removed else 'nothing'}",
          flush=True)

    start = time.monotonic()
    if verbose:
        proc = subprocess.run(["xmake", "-y"], cwd=ref_dir)
        out = ""
    else:
        proc = subprocess.run(["xmake", "-y"], cwd=ref_dir, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        out = proc.stdout or ""
    elapsed = time.monotonic() - start

    if proc.returncode != 0:
        if out:
            print(out.rstrip(), file=sys.stderr)
        return f"xmake exited {proc.returncode}"
    # xmake reports success per target, so a .so that never appeared -- a
    # renamed target, a set_targetdir pointing elsewhere -- would otherwise be
    # discovered later, by a run that imports the previous build or none at all.
    if not os.path.isfile(os.path.join(ref_dir, so_name)):
        if out:
            print(out.rstrip(), file=sys.stderr)
        return f"build reported success but produced no {so_name}"

    print(f"{test_name}: built {so_name} in {elapsed:.1f}s", flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Clean and rebuild benchmark reference kernels.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--test", metavar="NAME",
                        help="benchmark under benchmark/<NAME>/ (e.g. advect_rk1)")
    target.add_argument("--all", action="store_true",
                        help="every benchmark that has a ref/xmake.lua")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="stream xmake's output instead of showing it only on failure")
    args = parser.parse_args()

    if shutil.which("xmake") is None:
        sys.exit("xmake not found on PATH")

    # --test is the one-off; --all names the set, and gets the
    # progress counter and the closing summary that only make sense over a run
    # long enough to lose a single line in.
    if args.test:
        tests, batch = [args.test], False
    else:
        tests, batch = _all_tests(), True
        if not tests:
            sys.exit(f"no benchmark in {_BENCH_ROOT} has a ref/xmake.lua")

    failed = []
    for i, test_name in enumerate(tests, 1):
        if batch:
            print(f"[{i}/{len(tests)}]", end=" ", flush=True)
        error = build(test_name, args.verbose)
        if error is not None:
            failed.append((test_name, error))
            print(f"{test_name}: FAILED -- {error}", file=sys.stderr, flush=True)

    # The per-test line above already said what went wrong, so the summary is
    # only worth printing when there were other builds to lose it among.
    if batch:
        print(f"\nbuilt {len(tests) - len(failed)} of {len(tests)}")
        for test_name, error in failed:
            print(f"  {test_name}: {error}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
