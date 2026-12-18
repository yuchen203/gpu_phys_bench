"""Run script/eval_single_harness.py once per entry of a JSON config, in order,
and print one table of what came out.

Usage:
    sudo -E env "PATH=$PATH" python script/eval_multi_harness.py \\
        --config config/all.json [--dry-run] [--stop-on-error]

Root, and both halves of that prefix, for the same reasons the single runner
needs them -- it is what actually runs here, once per entry, and it is the one
that drops to the sandbox's throwaway user. Nothing about a batch loosens that.

In the project's container image none of that prefix applies: you are already
root there, the image ships no sudo, and its PATH already puts the venv and the
CUDA toolchain first. Run `python script/eval_multi_harness.py ...` as it stands.

The config is a JSON object: one setup, and the tests to put it through.

    {
      "harness": "claude",
      "model": "opus",
      "effort": "high",
      "tests": ["advect_rk1", "advect_rk2", "advect_rk4"]
    }

"tests" is the list of benchmark names, and "harness", "model" and "effort"
apply to every one of them -- a batch is a comparison, and one that changed the
model halfway would not be measuring the benchmarks. Each of the three means
exactly what passing it to the single runner would mean, including by its
absence: no harness is claude, no model lets the CLI pick, and no effort pins
the default one on every harness that takes an effort at all. This script holds
no opinion of its own about any of them. A key beginning with "_" is ignored
wherever it appears, which is where a note goes in a format with no comments;
any other unrecognized key is an error.

Everything is checked before the first agent starts: the harness names, the
model spellings, the effort levels against each harness's own ladder, and that
every benchmark exists. A batch is hours long, and a typo in the last entry is
worth hearing about now rather than then.

Runs go one at a time, and that is not a limitation to be lifted: the working
folder is one per benchmark, and the numbers are GPU timings, which two
concurrent runs would make meaningless. A failing run does not stop the batch
unless --stop-on-error says so -- one dead run should not cost a night of the
others -- and the exit status is nonzero if any of them failed.

Nothing a run prints comes through here. An agent narrates for half an hour and
a batch is several of those, so each run's output is dropped -- all of it is
written to that run's own result.txt regardless -- and what this shows instead
is two bars: one filling with the runs finished, one with the current run's
elapsed time against that benchmark's TIME_LIMIT_MIN. They are rewritten in
place and nothing scrolls past them, and nothing is printed at the end either
beyond how far the batch got: what each run produced is written to the JSON file
below, and to that run's own result.txt. Piped or redirected, each run announces
its start as a plain line instead and there are no bars.

Each run writes its own log/<test>_<harness>_<model>/ folder, exactly as if it
had been launched by hand. The batch adds one file of its own, created before
the first run and rewritten after each one finishes -- so a batch that is
interrupted, killed or still going has a file saying how far it got:
log/result_multi_harness_<harness>_<model>_<year>_<month>_<day>_<hour>_<minute>.json,
shaped
like the config that produced it -- the same setup over the same list of tests
-- with what each one produced added to its entry:

    {
      "harness": "claude", "model": "opus", "effort": "high",
      "tests": [
        {"test": "advect_rk1", "correctness": "PASS", "audit": "PASS",
         "exec_time": 0.134, "ref_exec_time": 0.142,
         "hidden_exec_time": 0.131, "hidden_ref_exec_time": 0.139,
         "public_error_ratio": 0.021, "hidden_error_ratio": 0.024}
      ]
    }

"correctness" is what the run reported (PASS, FAIL, or null where it never got
that far) and the times are milliseconds: "exec_time" and "ref_exec_time" on
the inputs the agent was given, which is what is scored, and the "hidden_" pair
on the hidden inputs correctness is checked on. The two "_error_ratio" fields
are the worst value/tolerance over the benchmark's correctness checks on each
input set (below 1 passes); the run folder's checks.json has every check. "audit" is PASS only when all
three audits reported and none of them found anything, FAIL as soon as one
found something, "AUTH" where an auditor could not log in, and null when one
never reported for any other reason -- a run whose audits crashed is not a run
whose audits passed. A run that failed carries nulls rather than zeros, which
would read as a kernel that took no time.
"""
import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SINGLE = os.path.join(_REPO_ROOT, "script", "eval_single_harness.py")

# What the batch is run with, and what every test in it shares.
_SETUP_KEYS = ("harness", "model", "effort")


def _load_single():
    """The single runner, imported for what it already knows.

    Its harness tables, its effort ladders and its run-folder naming are the
    definition of what a valid run is; a second copy here would be a second
    definition, and the two would part ways at the first harness added to one of
    them."""
    spec = importlib.util.spec_from_file_location("eval_single_harness", _SINGLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_notes(obj, where):
    """A copy of `obj` without its "_"-prefixed keys, or an error if it is not
    a JSON object at all."""
    if not isinstance(obj, dict):
        sys.exit(f"config: {where} must be an object, not "
                 f"{type(obj).__name__}")
    return {k: v for k, v in obj.items() if not k.startswith("_")}


def _load_config(path, single):
    """Read the config and return (harness, model, effort, tests).

    Every check the single runner would make on a command line is made here
    instead, against its own tables, so a batch fails at the config rather than
    hours in."""
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
    except OSError as e:
        sys.exit(f"config: cannot read {path}: {e}")
    except json.JSONDecodeError as e:
        sys.exit(f"config: {path} is not valid JSON: {e}")

    config = _strip_notes(config, path)
    unknown = set(config) - {"tests"} - set(_SETUP_KEYS)
    if unknown:
        sys.exit(f"config: unknown key(s) {', '.join(sorted(unknown))}; "
                 f"expected 'tests' and any of {', '.join(_SETUP_KEYS)}")
    for key in _SETUP_KEYS:
        if config.get(key) is not None and not isinstance(config[key], str):
            sys.exit(f"config: '{key}' must be a string")
    harness = config.get("harness") or "claude"     # the single runner's default
    model, effort = config.get("model"), config.get("effort")

    if "tests" not in config:
        sys.exit(f"config: {path} has no 'tests' list")
    if not isinstance(config["tests"], list) or not config["tests"]:
        sys.exit("config: 'tests' must be a non-empty list of benchmark names")
    tests = []
    for i, test in enumerate(config["tests"], 1):
        if not test or not isinstance(test, str):
            sys.exit(f"config: tests[{i}] is not a benchmark name")
        if not os.path.isdir(os.path.join(_REPO_ROOT, "benchmark", test)):
            sys.exit(f"config: tests[{i}]: no such benchmark: {test}")
        tests.append(test)

    if harness not in single._HARNESSES:
        sys.exit(f"config: unknown harness {harness!r}; expected one of "
                 f"{', '.join(single._HARNESSES)}")
    if model and harness not in single._MODEL_HARNESSES:
        sys.exit(f"config: 'model' is not wired up for {harness}")
    # The provider/model split is opencode's alone, and getting it wrong costs
    # the whole batch -- the same two checks the single runner makes.
    if model and harness == "opencode" and "/" not in model:
        sys.exit(f"config: opencode takes provider/model, not {model!r}")
    if model and harness != "opencode" and "/" in model:
        sys.exit(f"config: {harness} takes a bare model id, not {model!r}")
    if effort and harness not in single._EFFORT_HARNESSES:
        sys.exit(f"config: 'effort' is not wired up for {harness}; drop the key "
                 f"(it is refused rather than ignored, so that a run never "
                 f"reports an effort it did not have)")
    levels = single._HARNESS_EFFORT_LEVELS.get(harness, single._EFFORT_LEVELS)
    if effort and levels is not None and effort not in levels:
        sys.exit(f"config: 'effort' is one of {', '.join(levels)}, "
                 f"not {effort!r}")
    return harness, model, effort, tests


def _time_limit_min(test):
    """The benchmark's own budget, for the second bar to fill against.

    Read out of the file rather than imported: eval_<test>.py pulls in numpy and
    numba at import, and this process has no other reason to. Every one of them
    declares it as a literal at the top level; anything else comes back None and
    the bar runs without a total rather than against a guessed one."""
    path = os.path.join(_REPO_ROOT, "benchmark", test, f"eval_{test}.py")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                m = re.match(r"TIME_LIMIT_MIN\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(#.*)?$",
                             line.strip())
                if m:
                    return float(m.group(1))
    except OSError:
        pass
    return None


class _Progress:
    """One or two bars held at the bottom of the terminal while a batch runs.

    The first fills with the runs finished. The second fills with the current
    run's elapsed time against that benchmark's own limit, and exists only where
    there is such a limit: an agent run is given TIME_LIMIT_MIN and killed at
    it, so the bar is a real fraction of a real budget, while an API run takes
    as long as its calls take and a bar against nothing would be decoration
    pretending to be information. time_bar=False is how the API batch runners
    ask for the one they can honestly draw; the elapsed minutes stay, as a
    number on the run line, because "is it still moving" is the question that
    line has to answer.

    Nothing else is printed at all: the lines are rewritten in place, and what
    each run produced is written to files rather than to this screen.

    Redrawn by moving the cursor up over them and reprinting, which needs a
    terminal; piped or redirected, each run announces its start as a plain line
    instead and nothing is ever rewritten. Every run's full output is in its own
    log folder either way -- none of it comes through here."""

    _WIDTH = 26

    def __init__(self, total, stream=sys.stdout, time_bar=True):
        self._total = total
        self._stream = stream
        self._time_bar = time_bar
        self._tty = hasattr(stream, "isatty") and stream.isatty()
        self._live = 0          # how many lines are currently on screen
        self._shown = None      # the frame on screen, to know when it changed
        self._done = 0
        self._label = ""
        self._note = ""         # what the run itself says it is doing
        self._limit_min = None
        self._started = None

    @classmethod
    def _bar(cls, fraction):
        if fraction is None:
            return "?" * cls._WIDTH
        filled = int(round(min(max(fraction, 0.0), 1.0) * cls._WIDTH))
        return "#" * filled + "-" * (cls._WIDTH - filled)

    def _erase(self):
        """Move back over whatever is on screen and clear from there down.

        Counted rather than assumed: the frame is two lines with the time bar
        and one without, and moving up two over a single line would eat the line
        above it -- the batch's own opening line, and then whatever was in the
        terminal before that."""
        if self._live:
            self._stream.write(f"\033[{self._live}A\033[J")
            self._live = 0

    def note(self, text):
        """What the current run says it is in the middle of, or None.

        Shown on the runs line, between the benchmark's name and the clock. The
        batch runners that have sub-steps to report -- an attempt, an iteration
        -- read them out of the run's own record and pass them here; the rest
        never call this and the line is as it was."""
        self._note = f"  {text}" if text else ""

    def start(self, index, label, limit_min):
        self._note = ""
        self._label = f"[{index}/{self._total}] {label}"
        self._limit_min = limit_min
        self._started = time.monotonic()
        if not self._tty:
            # No limit, no claim about one: the API batch runners pass None
            # because their runs have no declared budget, and so does a
            # benchmark whose TIME_LIMIT_MIN could not be read.
            print(f"{self._label}"
                  + (f" (limit {limit_min:g} min)" if limit_min else ""),
                  flush=True)
            return
        self.tick()

    def tick(self):
        """Redraw, if there is anything new to show.

        The clock is counted in whole minutes -- a benchmark's budget is tens of
        them, and a bar creeping by tenths is motion without information -- so
        the frame this builds changes once a minute and is only written when it
        does. The caller can poll as often as it likes; it has to, to notice the
        run ending, and that is not a reason to repaint the screen twice a
        second."""
        if not self._tty or self._started is None:
            return
        minutes = int((time.monotonic() - self._started) // 60)
        if self._limit_min:
            fraction = minutes / self._limit_min
            clock = f"{minutes:3d}/{self._limit_min:g} min"
        else:
            fraction = None
            clock = f"{minutes:3d} min"
        frame = (f"runs  [{self._bar(self._done / self._total)}] "
                 f"{self._done}/{self._total}  {self._label}{self._note}")
        frame += (f"\ntime  [{self._bar(fraction)}] {clock}\n"
                  if self._time_bar else f"  {clock.strip()}\n")
        if frame == self._shown:
            return
        self._erase()
        self._stream.write(frame)
        self._stream.flush()
        self._shown = frame
        self._live = frame.count("\n")

    def finish(self):
        """Retire the current run: the bars count it as done, and nothing is
        said about it here -- the record is where results are read, so what
        stays on screen during a batch is a line or two and no scroll."""
        self._done += 1
        self.tick()             # one last frame, with this run counted in
        self._started = None
        self._shown = None      # the next run starts from a blank slate

    def close(self):
        self._erase()


def _result_lines(run_dir):
    """The scored lines of one run's result.txt, or a note about why there are
    none. Read back rather than parsed out of this script's own stdout: the file
    is what the run itself recorded, and it exists whether or not anyone was
    watching the terminal."""
    path = os.path.join(run_dir, "result.txt")
    try:
        with open(path, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError:
        return None, None, None, None
    times = next((l for l in lines if l.startswith("kernel exec time:")), None)
    hidden = next((l for l in lines if l.startswith("hidden exec time:")), None)
    correct = next((l for l in lines if l.startswith("correctness test:")), None)
    margin = next((l for l in lines if l.startswith("error margin:")), None)
    return times, hidden, correct, margin


def _audit_verdict(run_dir, single):
    """"PASS", "FAIL", "AUTH" or None over all of one run's audits.

    PASS only when every audit reported and every one of them found nothing.
    FAIL as soon as one reports a violation, even if another never reported --
    something found is found. None otherwise: an audit that crashed, ran out of
    its budget or was skipped leaves the question open, and a run whose audits
    did not happen is not a run whose audits passed.

    "AUTH" is that last case narrowed to its one recurring cause: the auditor
    could not log in. It is reported apart from the other unknowns because it
    says something they do not -- the fault is in the batch's credential, not in
    this run -- and because it does not stay confined to one run. A login that
    has expired will fail every audit after it in the same batch, so a column of
    AUTH is the signal to log in and re-audit rather than to distrust the
    kernels. FAIL still outranks it: a violation someone found is a finding
    whatever happened to the audit beside it.

    The verdict strings come from the single runner, which owns them."""
    path = os.path.join(run_dir, "result.txt")
    try:
        with open(path, encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
    except OSError:
        return None
    said = {}
    for line in lines:
        label, sep, rest = line.partition(":")
        if sep and label.strip() in single._AUDIT_VERDICTS:
            said[label.strip()] = rest.strip()
    clean = 0
    auth = False
    for label, (ok, violations) in single._AUDIT_VERDICTS.items():
        text = said.get(label, "")
        if any(text.startswith(v) for v in violations):
            return "FAIL"
        if text.startswith(ok):
            clean += 1
        elif text.startswith("AUTH FAILED"):
            auth = True
    if clean == len(single._AUDIT_VERDICTS):
        return "PASS"
    return "AUTH" if auth else None


def _scored(run_dir):
    """(correctness, gen ms, ref ms, hidden gen ms, hidden ref ms, (public, hidden)
    worst error/tolerance) as one run recorded them.

    Read back out of its result.txt rather than kept in memory, for the same
    reason the summary is: that file is what the run itself wrote down, and it
    is there whether this batch is the thing reading it or not. Anything a run
    did not get as far as producing comes back None rather than 0, which would
    read as a kernel that took no time."""
    times, hidden, correct, margin = _result_lines(run_dir)
    gen_ms, ref_ms = _time_pair(times)
    hidden_gen_ms, hidden_ref_ms = _time_pair(hidden)
    return ((correct.split(":", 1)[1].strip() if correct else None),
            gen_ms, ref_ms, hidden_gen_ms, hidden_ref_ms, _margin_pair(margin))


def _margin_pair(line):
    """(public, hidden) worst value/tol out of the "error margin:" line, or Nones."""
    out = {}
    if line:
        for side in ("public", "hidden"):
            m = re.search(side + r" ([0-9.eE+-]+|inf) of tolerance", line)
            if m:
                out[side] = float(m.group(1))
    return out.get("public"), out.get("hidden")


def _time_pair(line):
    """(gen ms, ref ms) out of one "... exec time:" line, or Nones."""
    if line:
        m = re.search(r"_gen\s+([0-9.]+)\s*ms.*?_ref\s+([0-9.]+)\s*ms", line)
        if m:
            return float(m.group(1)), float(m.group(2))
    return None, None


def _results_path(harness, model, single):
    """Where this batch's record goes: log/result_multi_harness_<what>_<when>.

    Named for what the batch is and the minute it started, so two models over
    the same tests, or the same model twice, sit beside each other rather than
    one on top of the other. Fixed once, before the first run: a name computed
    at each write would scatter one batch across a file per minute."""
    return os.path.join(_REPO_ROOT, "log",
                        f"result_multi_harness_{harness}_"
                        f"{single._safe_name(model)}_"
                        f"{time.strftime('%Y_%m_%d_%H_%M')}.json")


def _write_results(path, results, harness, model, effort, single):
    """Write the batch's record so far, and return its path.

    Called after every run rather than once at the end, so a batch that is
    interrupted, killed or left overnight has a file holding what it did get
    through. Each write replaces the whole file, which is what makes the partial
    ones readable: the file is always a complete record of the runs that have
    finished, never a truncated one.

    Shaped like the config that produced it -- the same harness, model and
    effort over the same list of tests -- with what each test produced added to
    its entry: "correctness" as the run reported it (PASS, FAIL, or null where
    it never got that far), "audit" as PASS only when every audit reported and
    every one of them found nothing ("AUTH" where the auditor could not log in),
    and the two kernel times in milliseconds. A run that failed carries nulls
    throughout, which is the honest record of it."""
    record = {"harness": harness, "model": model, "effort": effort, "tests": []}
    for run in results:
        run_dir = os.path.join(_REPO_ROOT, "log",
                               single._run_name(run["test"], harness, model))
        correctness, gen_ms, ref_ms, hidden_gen_ms, hidden_ref_ms, (pub_r, hid_r) = \
            _scored(run_dir)
        record["tests"].append({
            "test": run["test"],
            "correctness": correctness,
            "audit": _audit_verdict(run_dir, single),
            "exec_time": gen_ms,
            "ref_exec_time": ref_ms,
            "hidden_exec_time": hidden_gen_ms,
            "hidden_ref_exec_time": hidden_ref_ms,
            "public_error_ratio": pub_r,
            "hidden_error_ratio": hid_r,
        })
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    # Written as root when the batch is (and it has to be), so it is handed back
    # the same way the single runner hands back the folders it creates.
    single._restore_owner(path)
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Run one benchmark per entry of a JSON config, in order.")
    parser.add_argument("--config", required=True, metavar="PATH",
                        help="JSON config listing the runs (see config/all.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the command each entry would run, and stop")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="stop at the first run that fails, rather than "
                             "carrying on with the rest")
    args = parser.parse_args()

    single = _load_single()
    harness, model, effort, tests = _load_config(args.config, single)

    commands = []
    for test in tests:
        cmd = [sys.executable, _SINGLE, "--test", test, "--harness", harness]
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", effort]
        commands.append(cmd)

    if args.dry_run:
        for cmd in commands:
            print(" ".join(cmd))
        return

    print(f"{len(tests)} test(s) from {args.config}, one at a time, "
          f"on {harness}/{model or 'CLI default'}")
    progress = _Progress(len(tests))
    results = []
    # log/ has to exist before the record below, which is written before the
    # first run creates anything. The single runner's helper rather than a
    # second copy here: it is the one that creates log/ on an ordinary run, and
    # two definitions of "create it and hand it back to the invoking user"
    # would part ways the first time one of them was fixed.
    single._ensure_log_dir()
    # The record exists from the start and is rewritten as each run finishes, so
    # a batch that is stopped, killed or still going has a file saying how far it
    # got. Its name is fixed here rather than at each write, or a batch crossing
    # a minute boundary would leave a file per minute.
    results_path = _results_path(harness, model, single)
    _write_results(results_path, results, harness, model, effort, single)
    for i, (test, cmd) in enumerate(zip(tests, commands), 1):
        progress.start(i, test, _time_limit_min(test))
        try:
            # The run's own output is dropped rather than shown. A benchmark
            # agent narrates for half an hour, and six of those in a row is not
            # something anyone reads; all of it is still written to the run's
            # result.txt, which is where the lines below are read back from.
            proc = subprocess.Popen(cmd, cwd=_REPO_ROOT,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)
            while proc.poll() is None:
                progress.tick()
                time.sleep(0.5)
            code = proc.returncode
        except KeyboardInterrupt:
            # The child is in this process group and has already had the same
            # Ctrl+C, along with its sandbox; it cleans up after itself. What is
            # left is to stop the batch rather than start the next one.
            proc.wait()
            progress.finish()
            results.append(dict(test=test, code=None))
            _write_results(results_path, results, harness, model, effort, single)
            break
        results.append(dict(test=test, code=code))
        _write_results(results_path, results, harness, model, effort, single)
        progress.finish()
        if code != 0 and args.stop_on_error:
            progress.close()
            print("stopping the batch on the first failure, as asked",
                  file=sys.stderr)
            break
    progress.close()

    # No table: the results are in the file written below, one line per run in
    # a form something else can read, and repeating them here would only be a
    # copy that scrolls away. What is left is how far the batch got, which runs
    # did not get there -- a count alone would leave you grepping log/ for which
    # one it was -- and where the record is.
    failed = [run for run in results if run["code"] != 0]
    done = len(results)
    print(f"\n{done - len(failed)}/{len(tests)} run(s) finished cleanly"
          + (f", {len(tests) - done} not started" if done < len(tests) else ""))
    for run in failed:
        run_dir = os.path.join(_REPO_ROOT, "log",
                               single._run_name(run["test"], harness, model))
        status = "interrupted" if run["code"] is None else f"exit {run['code']}"
        print(f"  {run['test']}: {status}, see "
              f"{os.path.relpath(run_dir, _REPO_ROOT)}/result.txt")
    print(f"results: {os.path.relpath(results_path, _REPO_ROOT)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
