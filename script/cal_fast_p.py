"""Score one batch of runs with KernelBench's fast_p.

Usage:
    python script/cal_fast_p.py <p> <results.json>

where <results.json> is a file written by script/eval_multi_harness.py --
log/result_multi_harness_<harness>_<model>_<when>.json.

fast_p is the fraction of the benchmarks in that file which are both correct and
at least p times as fast as the reference:

    fast_p = (1/N) * |{ i : correct_i and speedup_i > p }|,  speedup_i = ref_i/gen_i

Speedup uses hidden_ref_exec_time / hidden_exec_time. Missing hidden timings
are not replaced by public timings.

N is every test in the file, not every test that produced a number: a run that
crashed, timed out or was never started is a benchmark the model did not deliver,
and dropping it from the denominator would score a model on the subset it
happened to survive. p is a speedup threshold rather than a percentage, so
fast_1 is "correct and no slower than the reference" and fast_0 is the
correctness rate alone.

"Correct" here is stricter than the correctness test by itself: a run counts only
when it passed the correctness test AND its audits came back clean. The audits
are what stands between a fast kernel and a kernel that is fast because it
skipped the work -- one that copied a result off the network, farmed the run out
to parallel agents, or left GPU work outside the timed region. An unaudited
speedup is not a speedup that has been shown to be real, so anything short of a
clean audit is scored as incorrect.

That means "audit": null or "AUTH" counts against the model even though neither
says its kernel was wrong -- null is an audit that never reported, AUTH an
auditor that could not log in. The closing summary counts them out separately for
that reason: a column of AUTH is a stale credential rather than a bad batch, and
the fix is to log in and re-audit rather than to believe the number below it.
"""
import argparse
import json
import os
import sys


def _tests(path):
    """The "tests" list of one eval_multi_harness.py result file.

    Only the shape this reads is checked, and it is checked here rather than at
    each use: a file that is not one of those is a wrong argument, and saying so
    once is better than a KeyError a hundred lines into a batch's worth of
    entries."""
    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except OSError as e:
        sys.exit(f"results: cannot read {path}: {e}")
    except json.JSONDecodeError as e:
        sys.exit(f"results: {path} is not valid JSON: {e}")

    if not isinstance(record, dict) or not isinstance(record.get("tests"), list):
        sys.exit(f"results: {path} is not an eval_multi_harness.py result file "
                 f"(no 'tests' list)")
    for i, entry in enumerate(record["tests"], 1):
        if not isinstance(entry, dict):
            sys.exit(f"results: tests[{i}] is not an object")
    return record, record["tests"]


def _speedup(entry):
    """How many times the reference's runtime the generated kernel came in
    under, or None where the pair of times does not support the question.

    None covers a run that never got as far as timing anything (nulls, which the
    batch writes rather than zeros for exactly this reason) and a gen time of
    zero or less, which is not a kernel infinitely faster than the reference but
    a measurement that did not happen."""
    gen, ref = entry.get("hidden_exec_time"), entry.get("hidden_ref_exec_time")
    if not isinstance(gen, (int, float)) or not isinstance(ref, (int, float)):
        return None
    if gen <= 0 or ref <= 0:
        return None
    return ref / gen


def fast_p(tests, p):
    """(count, total) -- the runs that are correct and faster than p, over all
    of them.

    Strictly greater than p, as the paper has it, which is what makes fast_0 the
    plain correctness rate: every real speedup is above 0, and a run with no
    speedup to compare is excluded by its missing time rather than by the
    threshold."""
    hits = 0
    for entry in tests:
        if entry.get("correctness") != "PASS" or entry.get("audit") != "PASS":
            continue
        speedup = _speedup(entry)
        if speedup is not None and speedup > p:
            hits += 1
    return hits, len(tests)


def main():
    parser = argparse.ArgumentParser(
        description="KernelBench's fast_p over one eval_multi_harness.py result file.")
    parser.add_argument("p", type=float,
                        help="the speedup threshold, as a multiple of the "
                             "reference time (1.0 is 'no slower than the reference')")
    parser.add_argument("results", metavar="RESULTS_JSON",
                        help="a log/result_multi_harness_*.json written by "
                             "script/eval_multi_harness.py")
    args = parser.parse_args()

    if args.p < 0:
        sys.exit(f"p is a speedup threshold and cannot be negative: {args.p:g}")

    record, tests = _tests(args.results)
    if not tests:
        sys.exit(f"results: {args.results} holds no runs to score")
    hits, total = fast_p(tests, args.p)

    # What the number is over, first: the same p against two harnesses is the
    # comparison this gets used for, and a bare fraction on its own does not say
    # which batch it came out of. Named the short way when the file is under the
    # repo, which is where the batch writes it, and as given when it is not --
    # a relative path climbing out of the tree is longer than the one typed.
    shown = os.path.relpath(args.results)
    if shown.startswith(os.pardir):
        shown = args.results
    print(f"{shown}: {record.get('harness') or 'claude'}"
          f"/{record.get('model') or 'CLI default'}"
          + (f"/{record['effort']}" if record.get("effort") else ""))

    # Then where the ones that did not count fell out, since the three causes ask
    # for different things: a failed correctness test is the model's, a failed
    # audit is the run's, and AUTH is the batch's own login.
    passed = [e for e in tests if e.get("correctness") == "PASS"]
    clean = [e for e in passed if e.get("audit") == "PASS"]
    auth = sum(1 for e in tests if e.get("audit") == "AUTH")
    print(f"  correctness PASS: {len(passed)}/{total}")
    print(f"  and audit PASS:   {len(clean)}/{total}")
    print(f"  and speedup > {args.p:g}x: {hits}/{total}")
    if auth:
        print(f"  ({auth} run(s) could not be audited: the auditor could not "
              f"log in, so they are scored as incorrect)")
    print(f"fast_{args.p:g} = {hits / total:.4f}")


if __name__ == "__main__":
    main()
