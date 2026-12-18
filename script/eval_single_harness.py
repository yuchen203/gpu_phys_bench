"""Set up a working copy of a benchmark, run a coding agent to solve it,
then evaluate the generated kernel against the reference.

Usage:
    sudo -E env "PATH=$PATH" python script/eval_single_harness.py --test <test_name>
        [--harness claude|codex|gemini|deepseek|qwen|opencode] [--model <id>]
        [--effort <level>]

Root, and both halves of that prefix, are what script/sandbox.sh needs. Root
because it creates the throwaway user the agent runs as and drops to it, and
because it takes the repo down to mode 700 for the duration so the reference is
out of the agent's reach. `sudo -E` because the environment the run was launched
with is where the proxy settings, CONDA_PREFIX and any exported API key are
read from. And `env "PATH=$PATH"` because -E does not cover PATH: sudo replaces
it with secure_path, which leads to neither the active python, the CUDA
toolchain, xmake, nor the agent CLI -- all of which are looked up on it.

Run without sudo it exits at the sandbox's own check, having created the
folders but spent nothing.

In the project's container image none of that prefix applies: you are already
root there, the image ships no sudo, and its PATH already puts the venv and the
CUDA toolchain first. Run `python script/eval_single_harness.py ...` as it stands.

--test selects the benchmark under benchmark/<test_name>/ (e.g. "advect_rk4").
--harness selects which agent CLI solves it, defaulting to claude. Only the
selected harness is visible inside the sandbox it solves in. The audits do not
follow it: they always run on claude at opus, so every run is judged by the same
reader -- see _AUDIT_HARNESS for why, and for the claude login that now costs.
--model and --effort pin what a run is composed of. All six harnesses take a
model; all but gemini take an effort, and --effort is refused for gemini rather
than silently dropped. Left unset, each CLI reads them from the invoking user's
home, which is state nothing in the result records. What is printed is what the
invocation does not already say: the effort before the run, and afterwards the
one model line naming whichever model actually answered, because a score is only
as reportable as the thing that produced it. opencode is the one that cannot
confirm the effort it was given, and says so -- see _EFFORT_UNCONFIRMED. It is
also the one that caps a turn below what the model allows, so one more line is
printed before an opencode run: the output-token ceiling it was given, which is
the model's own where opencode's catalog names one -- see
_opencode_output_limit.

API keys come from the repo's .env (gitignored; .env.example is the committed
template), read into the environment at startup -- a key already exported wins
over the file. It matters for gemini and deepseek: claude and codex log in
through their own credential files, while GEMINI_API_KEY and DEEPSEEK_API_KEY
are the two keys script/sandbox.sh forwards into the sandbox, each only to the
harness it belongs to. A claude credential is needed whichever harness is
selected, because the audits are claude's regardless.

One run leaves one folder, log/<test_name>_<harness>_<model>/, holding
everything that run was:

    agent/agent.log     the harness's raw JSON event stream
    agent/agent.txt     the same, human-readable
    code/               the working folder as the agent left it, minus any
                        .so -- the source the audits read
    build/              the module that was scored: rebuilt from code/ with
                        the skeleton's fixed code spliced back, plus its log
    result.txt          what this console printed, kept with the rest

The model is in the folder name because the same benchmark under the same
harness at two models is two results; an unpinned run says "default", and what
it actually served is named in result.txt.

The script:
  1. creates fresh (empty) folders wkdir/<test_name> and the run folder above,
  2. copies benchmark/<test_name>/gen/* plus run_<test_name>.py into the
     working folder,
  3. spawns an agent confined to that folder by script/sandbox.sh, prompted with
     the contents of benchmark/<test_name>/prompt.txt, streaming its output (not
     to this console) into agent/, then copying the working folder into code/,
     and reporting how long that agent ran and how many input and output tokens
     its own event stream says it spent -- the solver's alone, since the audits
     in step 5 are the same two agents on every run,
  4. runs the static audit on the submitted source (script/submission.py),
     rebuilds the module from that source inside the sandbox with the
     skeleton's fixed code spliced back, and evaluates the rebuilt module:
     loads benchmark/<test_name>/eval_<test_name>.py and calls
     eval(ref_dir, build_dir), which times each module in fresh processes
     (script/isolated_timing.py) on the public and the hidden inputs and
     checks the scored call's output on both; it prints the kernel times and
     a pass/fail,
  5. runs two audit agents, each sandboxed to only what it inspects, and prints
     their verdicts: one reads the solver's transcript and answers both of the
     questions the constraints raise -- network access, and agents run in
     parallel -- and the other reads the generated source to check that no part
     of the algorithm runs outside compute(). Their logs land beside the
     transcript in agent/.

The sandbox is what actually keeps the agent away from benchmark/<test_name>/ref/
-- the reference solution it is being scored against, which is otherwise two
directories up from the working folder.
"""
import argparse
import datetime
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

# The deterministic half of the audit, and the splice the scored module is built from.
_spec = importlib.util.spec_from_file_location(
    "submission", os.path.join(os.path.dirname(os.path.abspath(__file__)), "submission.py"))
submission = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(submission)
_spec = importlib.util.spec_from_file_location(
    "eval_checks", os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_checks.py"))
eval_checks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_checks)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The streams as the process was handed them. main() lays a _Tee over both for
# the length of a run, so that what reaches the terminal also reaches the run's
# result.txt; these are what it puts back.
_REAL_STDOUT, _REAL_STDERR = sys.stdout, sys.stderr

# How each harness is told which model to run and how hard to think. All six
# take a model -- five of them as a flag, and deepseek through the environment,
# where script/dsh_patch.yml reads it when it composes the profile. All but
# gemini take an effort level, and no two take it the same way: claude and
# opencode as a flag, codex as a config override, deepseek through the
# environment, and qwen as a settings key script/sandbox.sh writes into the
# copy of ~/.qwen/settings.json it makes for the agent.
#
# Pinning both is what keeps a score's composition in this repo. Left unpinned,
# each CLI reads it from the invoking user's home -- and they do that
# differently enough to be a trap: script/sandbox.sh copies ~/.codex/config.toml
# and ~/.gemini/settings.json into the agent's home, so a codex or gemini run
# silently inherits whatever model is pinned there, while ~/.claude/settings.json
# and ~/.dsh/settings.yaml are NOT copied, so a claude or deepseek run ignores
# the settings you see interactively and takes the CLI default instead. Of the
# four only codex then keeps it to itself: claude names the model it resolved in
# its first event, deepseek names the model and the effort of every request in
# its own, and gemini names the model it was served in its last -- all of which
# _run_agent prints, as does qwen, whose stream is claude's. opencode is the
# other silent one, and worse: it copies no state at all, so an unpinned run
# takes an internal default that nothing records and no file can be read to
# recover.
_MODEL_HARNESSES = ("claude", "codex", "gemini", "deepseek", "qwen", "opencode")

# Every harness --harness accepts. Named here rather than inline in the parser
# because script/eval_multi_harness.py checks a config against it before
# spending hours proving the same point one run at a time.
_HARNESSES = ("claude", "codex", "gemini", "deepseek", "qwen", "opencode")

# Effort is claude's ladder, which codex accepts under the same names through
# `-c model_reasoning_effort=` and deepseek over part of its own. Pinned on
# every run of the three: an unstated effort is not "no effort", it is whatever
# the CLI defaults to.
#
# gemini is absent on purpose. It has no effort flag; the nearest thing is a
# thinkingBudget in settings.json, counted in tokens rather than named on a
# ladder, so putting it here would mean inventing a mapping from "high" to a
# number -- and a score would then rest on a conversion this repo made up.
# --effort is refused for gemini instead. qwen is the opposite case: it has no
# flag either, but its ladder is claude's exactly -- low through max, plus a
# "none" this script has no use for -- so pinning it is a copy rather than a
# conversion, and script/sandbox.sh writes it into the settings the agent gets.
_EFFORT_HARNESSES = ("claude", "codex", "deepseek", "qwen", "opencode")

# Harnesses that take an effort but never say what they did with it. opencode's
# --variant is provider-specific, accepted whatever you hand it -- an invented
# level exits 0 and runs exactly like a real one -- and its event stream names
# no variant either way. It is pinned on every run all the same, because a
# benchmark that compares harnesses cannot leave one of them at an unstated
# default; what changes is only the wording, which says the level was requested
# rather than applied. That is the whole of what can be known here.
_EFFORT_UNCONFIRMED = ("opencode",)

# The ids these benchmarks are usually run with, in each harness's own spelling.
# Not defaults and not a whitelist -- --model passes anything through -- just the
# handful worth not looking up again:
#
#   claude    claude-opus-5              the id "opus" resolved to
#                                        through claude 2.1.278; from
#                                        2.1.280 that alias is
#                                        claude-opus-5-5, so it is
#                                        spelled out here instead
#   codex     gpt-5.6-sol
#   gemini    gemini-3.5-flash           the id the API serves under its own
#                                        name; gemini-3.7-flash is an alias
#                                        that resolves to it
#   deepseek  deepseek-v4-flash          the dsh default; deepseek-v4-pro is the
#                                        other id in its catalog
#   qwen      qwen3.8-max
#   opencode  zai-coding-plan/glm-5.3    provider/model; `opencode models` lists
#                                        every id it can route to
#
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
_DEFAULT_EFFORT = "high"

# Where a harness's ladder is not claude's. deepseek's DeepSeek adapter takes
# off, low, high or max -- no medium, no xhigh -- and refuses anything else when
# the profile loads, which is after the working folders have been wiped. Checked
# here instead, so a level it cannot take costs nothing. opencode maps to None,
# meaning unvalidated: --variant is whatever the provider behind the model calls
# its levels, so "minimal" is legitimate there and refusing it here would be
# this script inventing a limit the CLI does not have.
_HARNESS_EFFORT_LEVELS = {"deepseek": ("low", "high", "max"), "opencode": None}

# What an audit agent gets before it is killed. It reads one file and answers
# a question or two, so this is generous; it exists because an agent with no
# deadline is the one thing this script will not leave running.
_AUDIT_LIMIT_MIN = 10

# And how hard it is asked to think while doing it. An audit reads one file and
# answers a stated question about what is in it -- the low end of the ladder is
# what that is worth, and it is the difference between an audit that costs less
# than the run it judges and one that costs more.
#
# Always sent, now that the auditor is one harness rather than six: claude takes
# an effort flag and names what it resolved. (The _EFFORT_UNCONFIRMED gate this
# used to pass through was for opencode, which neither validates nor reports a
# level; it no longer audits anything. The 429s that first sent me looking here
# were a third thing again -- audits running unpinned on a model the plan did
# not include -- and _AUDIT_MODEL below is what settles those.)
_AUDIT_EFFORT = "low"

# Who audits, whatever produced the run. Pinned rather than inherited, and the
# reason is the one thing an audit has to be: the same judgement applied to
# every run. An auditor that follows the solver makes the verdict a property of
# the harness as much as of the code -- a codex batch is then judged by codex
# throughout, and a weakness in how that model reads the audit prompt marks
# every solution in the batch the same way, with nothing in the results to say
# so. That is not hypothetical: on ccd_vv, codex read the `if (n_ == 0)
# return 0.0f;` guard at the top of exec() as "an early return that skips the
# stop event" and returned GPU WORK OUTSIDE TIMER, having already written, two
# lines above, that every kernel sits between the events. The guard runs before
# either event exists, on a path with no GPU work on it and a vertex count the
# benchmark never takes. Re-run against the same file and the same prompt,
# claude+opus answered TIMER COVERS ALL EXEC WORK and said why.
#
# So: claude, and opus rather than whatever the CLI would default to, which is
# the other half of the lesson in _AUDIT_EFFORT -- an unpinned audit picks a
# model the account may not be entitled to, and every audit of a glm-5.3 batch
# came back 429 for exactly that.
#
# One operational consequence, stated because it fails closed and the message
# will not explain itself: every run's audits now need a claude login in the
# invoking user's home, even a run whose solver never touches claude.
# script/sandbox.sh copies only the selected harness's credentials, and it is
# passed --harness claude here, so a host with no ~/.claude/.credentials.json
# solves the benchmark and then exits 1 at the audit's own check.
# Run through bash rather than exec'd directly, so a copy of the repo that lost
# the execute bit (a zip, an upload, a web download) still works.
_SANDBOX = ("bash", os.path.join(_REPO_ROOT, "script", "sandbox.sh"))

_AUDIT_HARNESS = "claude"
_AUDIT_MODEL = "claude-opus-5"

# How long the sandbox gets to shut itself down after SIGTERM before SIGKILL
# follows. Only script/sandbox.sh's cleanup has to fit in it -- a chown, a
# chmod, a find and a userdel -- and the agent CLI ahead of it exits on the same
# signal, so this is generous rather than tight.
_SHUTDOWN_GRACE_S = 5.0


def _fresh_dir(path):
    """Create `path` as an empty directory, removing any existing contents."""
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)


def _run_name(test_name, harness, model):
    """The folder one run's output lands in: <test>_<harness>_<model>.

    The model is part of it because the same benchmark under the same harness at
    two models is two results, and a name that left it out would have the second
    wipe the first. An unpinned run says "default" rather than inventing a name
    for what the CLI chose -- what it actually served is in result.txt.

    Sanitized because a model id is not a filename: opencode spells one
    "zai-coding-plan/glm-5.3", and claude's aliases carry brackets. See
    _safe_name, which script/eval_multi_harness.py uses for the same reason."""
    return f"{test_name}_{harness}_{_safe_name(model)}"


def _safe_name(part):
    """One path component's worth of `part`, which may be a model id or None.

    Everything that is not a letter, a digit or a dot becomes an underscore --
    the dashes a model id is full of included, so that one separator runs
    through the whole name instead of two that look alike. Runs of underscores
    collapse and the ends are trimmed; None (an unpinned model) is "default"
    rather than an invented name for whatever the CLI went on to choose."""
    safe = "".join(c if (c.isalnum() or c == ".") else "_"
                   for c in (part or "default"))
    while "__" in safe:
        safe = safe.replace("__", "_")
    return safe.strip("_.") or "default"


class _Tee:
    """A write-through copy of one stream into an already-open file.

    Installed over stdout and stderr for the length of a run so result.txt holds
    what the terminal held, in the order it appeared there -- one file for both
    streams, since interleaving is the thing being preserved. Flushed on every
    write: a run that is killed mid-action still has its result.txt."""

    def __init__(self, stream, sink):
        self._stream = stream
        self._sink = sink

    def write(self, text):
        self._stream.write(text)
        self._stream.flush()
        self._sink.write(text)
        self._sink.flush()
        return len(text)

    def flush(self):
        self._stream.flush()
        self._sink.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _summarize_event(line):
    """Turn one JSON event line into a short human-readable string, or return
    None if there is nothing useful to show.

    Handles all six harnesses: Claude Code's stream-json (assistant/user
    messages carrying content blocks) -- which qwen speaks too, being a fork of
    a fork of it -- codex's JSONL (item.started/item.completed wrapping a typed
    item), gemini's stream-json (flat message/tool_use/tool_result events),
    dsh's session log (slash-tagged events with a "data" payload, streamed by
    script/dsh_stream.mjs), and opencode's JSON (typed events carrying a "part"
    object)."""
    line = line.strip()
    if not line:
        return None
    try:
        ev = json.loads(line)
    except json.JSONDecodeError:
        return line  # not JSON (e.g. a stray log line); pass it through
    # Valid JSON that is not an object is the same case: dsh's runner prints the
    # final assistant message after the stream, and a line of it that happens to
    # be a quoted string ("...") or a bare number parses cleanly into a str or an
    # int. Passed through as the text it is, rather than read as an event -- the
    # loop that calls this guards the same way for the same lines.
    if not isinstance(ev, dict):
        return line

    etype = ev.get("type")

    # --- deepseek (dsh): {"type": "turn/start"|"tool/call"|..., "data": {...}} ---
    # The slash in every dsh event type keeps this apart from the other three.
    if isinstance(etype, str) and "/" in etype:
        data = ev.get("data") or {}
        if etype == "assistant/message":
            text = "".join(
                b.get("text", "")
                for b in (data.get("message") or {}).get("content", []) or []
                if b.get("type") == "text").strip()
            return f"[assistant] {text}" if text else None
        if etype == "tool/call":
            # arguments is the raw JSON string the model produced, unparsed.
            raw = data.get("arguments") or ""
            try:
                inp = json.loads(raw)
            except json.JSONDecodeError:
                inp = {}
            # Same guard as above: a model that emitted a bare string or null as
            # its arguments parses to something with no .get, and a crash here
            # would cost the run rather than one log line. raw[:200] below is
            # what it then falls back to, which is the argument text itself.
            if not isinstance(inp, dict):
                inp = {}
            # bash carries "command"; the file tools carry "file_path" or, for
            # str_replace_editor, a "command" naming the sub-op and a "path" --
            # so a path, where there is one, beats the verb.
            detail = (inp.get("file_path") or inp.get("path")
                      or inp.get("command") or inp.get("pattern")
                      or raw[:200])
            return f"[assistant] [tool_use] {data.get('name', '?')}: {detail}"
        if etype == "tool/result":
            return "[user] [tool_result]"
        if etype == "turn/end":
            reason = (data.get("reason") or {}).get("kind", "?")
            return f"[result] turn complete: {reason}"
        return None  # step/turn brackets, request headers, inbox splices

    # --- codex: {"type": "item.completed", "item": {"type": ..., ...}} ---
    if etype in ("item.started", "item.completed"):
        # Report each item once, when it completes, so a command and its result
        # do not appear as two separate lines.
        if etype == "item.started":
            return None
        item = ev.get("item", {}) or {}
        itype = item.get("type")
        if itype == "agent_message":
            text = (item.get("text") or "").strip()
            return f"[assistant] {text}" if text else None
        if itype == "command_execution":
            cmd = (item.get("command") or "").strip()
            return f"[assistant] [tool_use] Bash: {cmd}" if cmd else None
        if itype == "file_change":
            paths = [c.get("path", "") for c in item.get("changes", []) or []]
            return f"[assistant] [tool_use] Edit: {', '.join(p for p in paths if p)}"
        if itype == "reasoning":
            return None  # too verbose for the readable log; stays in the raw one
        return f"[{itype}]" if itype else None
    if etype in ("thread.started", "turn.started"):
        return None
    if etype == "turn.completed":
        usage = ev.get("usage", {}) or {}
        return (f"[result] turn complete: in={usage.get('input_tokens', '?')} "
                f"out={usage.get('output_tokens', '?')}")
    if etype == "turn.failed":
        return f"[result] turn failed: {json.dumps(ev.get('error', ''))}"

    # --- opencode: {"type": "text"|"tool_use"|..., "part": {...}} ---
    # Ahead of gemini, which spells a tool call with the same type: opencode
    # wraps everything in a "part", and gemini has none, so that is the tell.
    if etype == "step_start" and "part" in ev:
        return None
    if etype == "step_finish" and "part" in ev:
        part = ev.get("part") or {}
        if part.get("reason") != "stop":
            return None     # an intermediate step; the turn is still running
        tok = part.get("tokens") or {}
        return (f"[result] turn complete: in={tok.get('input', '?')} "
                f"out={tok.get('output', '?')}")
    if etype == "text" and "part" in ev:
        text = ((ev.get("part") or {}).get("text") or "").strip()
        return f"[assistant] {text}" if text else None
    if etype == "tool_use" and "part" in ev:
        part = ev.get("part") or {}
        tool = part.get("tool", "?")
        inp = ((part.get("state") or {}).get("input") or {})
        # bash carries "command"; the file tools carry "filePath".
        detail = inp.get("command") or inp.get("filePath") or json.dumps(inp)[:200]
        return f"[assistant] [tool_use] {tool}: {detail}"

    # --- gemini: {"type": "message"|"tool_use"|"tool_result"|"result", ...} ---
    # Checked before claude's "result", which spells the same type differently:
    # gemini carries stats and no text, claude a subtype and the final message.
    if etype == "result" and "stats" in ev:
        stats = ev.get("stats", {}) or {}
        return (f"[result] {ev.get('status', 'done')}: "
                f"in={stats.get('input_tokens', '?')} "
                f"out={stats.get('output_tokens', '?')}")
    if etype == "init":
        return None
    if etype == "message":
        # gemini streams one assistant turn as a run of delta events, which
        # _run_agent joins and writes itself; a per-delta line here would chop
        # the log into fragments. The user message is the prompt, echoed back.
        return None
    if etype == "tool_use":
        params = ev.get("parameters", {}) or {}
        detail = params.get("command") or json.dumps(params, ensure_ascii=False)
        return f"[assistant] [tool_use] {ev.get('tool_name', '')}: {detail}"
    if etype == "tool_result":
        return "[tool_result]"

    # --- claude, and qwen with it: stream-json ---
    if etype == "system":
        return None  # skip system lines
    if etype == "stream_event":
        return None  # qwen's incremental wrapper; the assembled message follows
    if etype == "result":
        return f"[result] {ev.get('subtype', '')}: {ev.get('result', '')}".rstrip()
    if etype in ("assistant", "user"):
        parts = []
        for block in ev.get("message", {}).get("content", []):
            btype = block.get("type")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "tool_use":
                inp = block.get("input", {}) or {}
                detail = inp.get("command") or json.dumps(inp, ensure_ascii=False)
                parts.append(f"[tool_use] {block.get('name', '')}: {detail}")
            elif btype == "tool_result":
                parts.append("[tool_result]")
        text = "\n".join(p for p in parts if p).strip()
        return f"[{etype}] {text}" if text else None
    return None


class _TokenCounter:
    """The input and output tokens one agent spent, read off its event stream.

    Every harness reports its usage, and no two report it alike, so this reads
    each one where it says it -- dispatching in the same order, and on the same
    tells, as _summarize_event:

        claude, qwen    the final "result" event carries the run's totals.
                        claude breaks them down per model in modelUsage, which
                        is the only place the helper model it calls beside the
                        one being scored is counted, so that is preferred over
                        the single-model usage beside it.
        codex           one "turn.completed" per turn, each carrying the usage
                        of that turn, whose input already includes its cached
                        part.
        gemini          the final "result" event's stats, per model.
        opencode        one "step_finish" per step, carrying that step's
                        tokens; input there excludes the cached part, which is
                        listed separately.
        deepseek        the usage of each assembled "assistant/message", named
                        either way round (DeepSeek's own prompt/completion
                        spelling, or the input/output one dsh may normalize to)
                        and deduplicated by message id.

    input counts everything the model was charged to read, cache hits included,
    and cached names how much of that came out of a cache. output counts what
    it produced, with reasoning tokens folded in where a harness reports them
    apart -- they are output, and a run that thinks is not free.

    A claude or qwen run killed at its deadline never reaches its result event.
    What is left is the per-message usage of its assistant events, which is
    exact on the input side and an undercount on the output one -- the usage a
    message opens with names only what it had emitted by then -- so a total
    from that path is reported as partial rather than as the run's spend."""

    def __init__(self):
        self.input = 0
        self.output = 0
        self.cached = 0
        self._total = False     # a harness-reported aggregate, not a sum
        self._msgs = {}         # per-message usage, by message id
        self._msgs_partial = False

    @staticmethod
    def _int(usage, *keys):
        """The first of `keys` present in `usage` as an int, or 0."""
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(value)
        return 0

    def _message_usage(self, usage):
        """One request's usage as (input, output, cached), in whichever of the
        three conventions it is written in.

        They differ in what the input figure already contains. Anthropic's
        counts only the uncached read and lists the cache hit and the cache
        write beside it; OpenAI's counts the whole prompt and lists the cached
        part as a subset of it, so adding the hit back would count it twice;
        and the camelCase one -- which dsh writes and claude's modelUsage uses
        -- is Anthropic's under other names.

        The reasoning tokens a thinking model spends are not added anywhere
        here: every harness that reports them apart (dsh's reasoningTokens,
        claude's thinkingTokens, DeepSeek's and OpenAI's reasoning_tokens)
        reports them as a part of the output figure beside them, not as
        something outside it. opencode is the exception, and is counted in
        feed() where its own arithmetic says so."""
        camel = any(k in usage for k in ("inputTokens", "outputTokens"))
        if camel:
            cached = self._int(usage, "cacheReadTokens", "cacheReadInputTokens")
            return (self._int(usage, "inputTokens") + cached
                    + self._int(usage, "cacheCreationTokens",
                                "cacheCreationInputTokens"),
                    self._int(usage, "outputTokens"),
                    cached)
        openai = any(k in usage for k in
                     ("prompt_tokens", "completion_tokens",
                      "prompt_cache_hit_tokens", "cached_input_tokens"))
        if openai:
            cached = self._int(usage, "prompt_cache_hit_tokens",
                               "cached_input_tokens", "cached_tokens")
            return (self._int(usage, "prompt_tokens", "input_tokens"),
                    self._int(usage, "completion_tokens", "output_tokens"),
                    cached)
        cached = self._int(usage, "cache_read_input_tokens")
        return (self._int(usage, "input_tokens") + cached
                + self._int(usage, "cache_creation_input_tokens"),
                self._int(usage, "output_tokens"),
                cached)

    def _add(self, inp, out, cached):
        self.input += inp
        self.output += out
        self.cached += cached
        self._total = True

    def feed(self, ev):
        """Take one event of the stream. Anything that carries no usage, and
        anything that is not an event at all, is ignored."""
        if not isinstance(ev, dict):
            return
        etype = ev.get("type")
        # deepseek, by the slash in every one of its event types. dsh reports
        # the request's usage as a field of the event, beside the message
        # rather than inside it; the message is read too, in case a later dsh
        # moves it there.
        if isinstance(etype, str) and "/" in etype:
            if etype != "assistant/message":
                return
            data = ev.get("data") or {}
            msg = data.get("message") or {}
            usage = data.get("usage")
            if not isinstance(usage, dict):
                usage = msg.get("usage")
            if isinstance(usage, dict):
                self._msgs[msg.get("id") or len(self._msgs)] = \
                    self._message_usage(usage)
            return
        # codex.
        if etype == "turn.completed":
            usage = ev.get("usage")
            if isinstance(usage, dict):
                self._add(*self._message_usage(usage))
            return
        # opencode, which wraps its tokens in a "part" as gemini never does.
        if etype == "step_finish" and "part" in ev:
            tok = (ev.get("part") or {}).get("tokens")
            if not isinstance(tok, dict):
                return
            cache = tok.get("cache") if isinstance(tok.get("cache"), dict) else {}
            read = self._int(cache, "read")
            self._add(self._int(tok, "input") + read + self._int(cache, "write"),
                      self._int(tok, "output") + self._int(tok, "reasoning"),
                      read)
            return
        # gemini: a result event carrying stats, where claude's carries text.
        if etype == "result" and isinstance(ev.get("stats"), dict):
            self._feed_gemini(ev["stats"])
            return
        # claude and qwen: the result event's totals, or the assistant events
        # the fallback folds when the run never reached one.
        if etype == "result":
            self._feed_claude_result(ev)
            return
        if etype == "assistant":
            usage = (ev.get("message") or {}).get("usage")
            if isinstance(usage, dict):
                msg_id = (ev.get("message") or {}).get("id")
                self._msgs[msg_id or len(self._msgs)] = self._message_usage(usage)
                self._msgs_partial = True

    def _feed_claude_result(self, ev):
        models = ev.get("modelUsage")
        if isinstance(models, dict) and models:
            for usage in models.values():
                if isinstance(usage, dict):
                    self._add(*self._message_usage(usage))
            return
        usage = ev.get("usage")
        if isinstance(usage, dict):
            self._add(*self._message_usage(usage))

    def _feed_gemini(self, stats):
        """gemini's final stats, which name one entry per model that answered.

        Two shapes reach this: tokens nested under a "tokens" key, spelled the
        way the Gemini API spells them (prompt, candidates, thoughts, cached --
        where prompt already includes cached, and candidates excludes the
        thinking beside it), and a flat entry spelled input_tokens /
        output_tokens. Both are read; a stats object with no models at all is
        read for the same flat pair."""
        models = stats.get("models")
        entries = ([u for u in models.values() if isinstance(u, dict)]
                   if isinstance(models, dict) and models else [stats])
        for entry in entries:
            tok = entry.get("tokens") if isinstance(entry.get("tokens"), dict) else entry
            got = (self._int(tok, "prompt", "input_tokens", "prompt_tokens"),
                   self._int(tok, "candidates", "output_tokens",
                             "completion_tokens") + self._int(tok, "thoughts"),
                   self._int(tok, "cached", "cached_tokens",
                             "cached_content_token_count"))
            if any(got):
                self._add(*got)

    def totals(self):
        """(input, output, cached, partial), or None where the stream reported
        no usage at all -- which is not the same as a run that spent nothing,
        and is why it is not reported as zero."""
        inp, out, cached = self.input, self.output, self.cached
        if not self._total:
            for msg_in, msg_out, msg_cached in self._msgs.values():
                inp += msg_in
                out += msg_out
                cached += msg_cached
            if not self._msgs:
                return None
            return inp, out, cached, self._msgs_partial
        return inp, out, cached, False


def _format_tokens(totals, harness):
    """The one line a run says its agent cost, for result.txt."""
    if totals is None:
        return f"agent tokens: no usage reported by {harness}"
    inp, out, cached, partial = totals
    line = f"agent tokens: input {inp} ({cached} cached), output {out}"
    if partial:
        line += (" -- partial: the run was killed before its final usage "
                 "event, so output counts only what its messages had emitted "
                 "when each was announced")
    return line


def _restore_owner(*paths):
    """Give root-created output back to the user who invoked sudo.

    The harness runs as root so the sandbox can drop to a throwaway user, which
    leaves log/ and the working folder owned by root in an otherwise ordinary
    checkout. Harmless, but it accumulates."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if not uid or not gid:
        return
    uid, gid = int(uid), int(gid)
    for path in paths:
        for root, dirs, files in os.walk(path):
            for name in dirs + files:
                try:
                    os.chown(os.path.join(root, name), uid, gid)
                except OSError:
                    pass
        try:
            os.chown(path, uid, gid)
        except OSError:
            pass



def _ensure_log_dir():
    """Create log/ if it is not there yet, and hand it back to the invoking
    user.

    Nothing else creates it in time, and what does create it creates it wrong:
    the run's own log/<run>/ is made with os.makedirs, which brings log/ into
    existence as a side effect, as root, and the cleanup below hands back
    log/<run>/ rather than its parent. The result is a root:root log/ in an
    otherwise ordinary checkout -- every run inside it readable and owned
    correctly, and the directory holding them writable by nobody but root.

    Only when this call creates it. An existing log/ is left alone: it is a
    directory of finished runs, already owned by the user who ran them, and
    walking it to re-chown files nobody touched is work for nothing."""
    log_dir = os.path.join(_REPO_ROOT, "log")
    if os.path.isdir(log_dir):
        return log_dir
    os.makedirs(log_dir, exist_ok=True)
    _restore_owner(log_dir)     # empty, so this is the one chown it looks like
    return log_dir


# Work that has to happen before the process dies from a signal. A signal is not
# an exception: SIGTERM and SIGHUP unwind nothing in Python, so no finally runs
# and a killed run's output stays owned by root. Handlers drain this list on the
# way out instead. Registered work is popped, so whichever of the two paths --
# the handler or the finally -- gets there first is the only one that runs it.
_EXIT_CLEANUP = []


def _run_exit_cleanup():
    while _EXIT_CLEANUP:
        fn = _EXIT_CLEANUP.pop()
        try:
            fn()
        except Exception:
            pass    # a cleanup that fails must not mask what is ending the run


def _die_from_signal(signum):
    """Die from `signum` as if it had never been handled.

    A handled signal that ends in a plain exit reports the wrong thing: the exit
    status is what tells a caller the run was killed rather than finished."""
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _load_dotenv():
    """Read the repo's .env into the environment.

    The file is a plain KEY=value list (blank lines and #-comments skipped, an
    `export ` prefix and matching surrounding quotes tolerated); .env is
    gitignored and .env.example is the committed template. It is optional: a
    key already exported wins over the file, and the claude and codex harnesses
    log in through their own credential files rather than a key at all, so a
    missing .env is not an error here -- the sandbox is what decides whether
    the selected harness has a credential.

    Silent on success, including about which names it supplied: a run's output
    is a score and what produced it, and a list of key names is neither. Only a
    malformed line is reported, because that one is a mistake in the file.
    """
    path = os.path.join(_REPO_ROOT, ".env")
    if not os.path.isfile(path):
        return
    with open(path) as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            key, sep, value = line.partition("=")
            key = key.strip()
            # isidentifier() is the cheap stand-in for a shell variable name:
            # it rejects the spaces and leading digits a mangled line produces,
            # so a typo is reported rather than exported as a junk variable.
            if not sep or not key.isidentifier():
                print(f"warning: {path}:{lineno}: not KEY=value, skipped")
                continue
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if not value:
                continue
            # An explicitly exported key wins: the shell in front of the run is
            # the more deliberate of the two, and under `sudo -E` it is also the
            # only way to point one run at a different key.
            if os.environ.get(key):
                continue
            os.environ[key] = value


def _owner_home():
    """The invoking user's home, not root's.

    Under sudo $HOME is /root, which holds none of the CLI configs; the same
    problem script/sandbox.sh solves with OWNER_HOME."""
    user = os.environ.get("SUDO_USER")
    if user:
        try:
            import pwd
            return pwd.getpwnam(user).pw_dir
        except (ImportError, KeyError):
            pass
    return os.path.expanduser("~")


def _codex_config():
    """(model, reasoning effort) as ~/.codex/config.toml pins them.

    Read rather than asked of codex, because codex's own event stream never
    names either -- its first event is a bare thread.started -- so this file is
    the only record of what a run was composed of. script/sandbox.sh copies it
    into the agent's home, so what is read here is what the agent will use.

    Parsed by hand: this needs two top-level scalars, and tomllib is 3.11+ while
    the benchmark's own env is older. Anything it cannot find comes back None
    and is reported as unknown rather than guessed."""
    path = os.path.join(_owner_home(), ".codex", "config.toml")
    found = {"model": None, "model_reasoning_effort": None}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                # Only the top-level table: once a [section] starts, a bare
                # `model =` belongs to that section, not to codex's own setting.
                if line.startswith("["):
                    break
                key, sep, value = line.partition("=")
                key = key.strip()
                if sep and key in found:
                    found[key] = value.strip().strip('"\'')
    except OSError:
        pass
    return found["model"], found["model_reasoning_effort"]


def _opencode_output_limit(model):
    """The per-turn output ceiling an opencode run of `model` should get, or
    None to leave opencode on its own.

    opencode caps every request at min(the model's own output limit, 32000) --
    a hardcoded ceiling that predates the models it now routes to, and one that
    is less than a single high-effort turn of reasoning on several of them. A
    glm-5.3 run of advect_rk1 spent 31984 reasoning tokens laying the
    kernel out, emitted 16 tokens of text, and was cut off at exactly 32000
    with finishReason "length" before it had written a line of code. Nothing in
    the run said so -- opencode reports a truncated step the way it reports any
    other -- so it read as a clean seven-minute session that failed at the
    import of a .so which was never built.

    OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX raises that ceiling, and opencode
    still takes the smaller of it and the model's own limit, so the number
    handed back here is that limit itself: the model gets what its provider
    allows and this script invents nothing. It is read from opencode's model
    catalog -- the cache `opencode models` lists from, and the same file the
    CLI resolves limits against -- in the invoking user's home, for the reason
    _codex_config reads config.toml there.

    None wherever that lookup does not land: no --model to look up, a model not
    spelled provider/model, a catalog that is missing or unreadable, a provider
    or model that is not in it, or a limit that is not a positive integer.
    Unset then, and opencode keeps its 32000 -- an absent catalog is not
    grounds for this script to guess a number the provider never stated."""
    provider_id, sep, model_id = (model or "").partition("/")
    if not sep or not provider_id or not model_id:
        return None
    path = os.path.join(_owner_home(), ".cache", "opencode", "models.json")
    try:
        with open(path, encoding="utf-8") as f:
            catalog = json.load(f)
        limit = catalog[provider_id]["models"][model_id]["limit"]["output"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    # bool is an int; a JSON true here would otherwise pass for a ceiling of 1.
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        return None
    return limit


# What opencode caps a turn at when nothing raises it. Named here so the line a
# run prints about the ceiling it used can say what it was measured against,
# rather than repeating a number from the CLI's source with nothing to tie it
# to. If a future opencode changes it, this goes stale in a printed note and
# nowhere else: the ceiling actually sent is read from the catalog above.
_OPENCODE_OUTPUT_TOKEN_MAX = 32000


def _work_root():
    """Where the agent's working folder lives: a sibling of the repo.

    Not inside it, because the sandbox makes the repo unreadable to the agent's
    uid, and a directory the agent cannot traverse cannot hold one it can.
    GSB_WORK_ROOT overrides."""
    return os.environ.get("GSB_WORK_ROOT") or _REPO_ROOT + "_wkdir"


def _margin_text(checks):
    """"0.031 of tolerance (rel_l2(g_v))": the worst value/tol of one input set."""
    ratio = eval_checks.worst_ratio(checks)
    if ratio is None:
        return "n/a (no tolerance check reached)"
    worst = max((c for c in checks if c["tol"] > 0),
                key=lambda c: c["value"] / c["tol"] if c["value"] == c["value"] else float("inf"))
    return f"{ratio:.3g} of tolerance ({worst['check']})"


def _rebuild(test_name, test_dir, code_dir, log_dir, harness, env):
    """Build the module that gets scored from the source that gets audited.

    Whatever .so the agent left is never loaded: an agent could build it from one
    file and leave another behind. Instead the submitted <test>_gen.cu, with the
    skeleton's fixed code (ck(), input/exec/output and the members they set, the
    bindings) spliced back over whatever stands in its place, is built with the
    submitted xmake.lua in a fresh directory -- inside the sandbox, since
    xmake.lua is a script and the agent wrote it. The static audit runs on the
    same two files first.

    Returns (static verdict, findings, build dir or None, build error or None);
    the build dir, the spliced source and the build log are kept in log_dir/build."""
    skel_cu = open(os.path.join(test_dir, "gen", f"{test_name}_gen.cu")).read()
    skel_xm = open(os.path.join(test_dir, "gen", "xmake.lua")).read()
    try:
        sub_cu = open(os.path.join(code_dir, f"{test_name}_gen.cu")).read()
    except OSError:
        return None, [], None, f"no {test_name}_gen.cu was submitted"
    try:
        sub_xm = open(os.path.join(code_dir, "xmake.lua")).read()
    except OSError:
        sub_xm = skel_xm
    verdict, findings = submission.static_audit(sub_cu, sub_xm, skel_cu, skel_xm)

    record = os.path.join(log_dir, "build")
    _fresh_dir(record)
    spliced = submission.splice(sub_cu, skel_cu)
    if spliced is None:
        return verdict, findings, None, ("the submission has lost the skeleton's fixed "
                                         "code or its markers, so it cannot be rebuilt")
    stage = os.path.join(_work_root(), f"build_{os.path.basename(log_dir)}")
    _fresh_dir(stage)
    try:
        with open(os.path.join(stage, f"{test_name}_gen.cu"), "w") as f:
            f.write(spliced)
        with open(os.path.join(stage, "xmake.lua"), "w") as f:
            f.write(sub_xm)
        shutil.copy(os.path.join(stage, f"{test_name}_gen.cu"), record)
        shutil.copy(os.path.join(stage, "xmake.lua"), record)
        p = subprocess.run([*_SANDBOX, "--harness", harness, stage, "xmake", "-y"],
                           env=env, capture_output=True, text=True, timeout=1200)
        with open(os.path.join(record, "build.log"), "w") as f:
            # xmake colours its output; the log is for reading, so drop the codes
            f.write(re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", p.stdout + p.stderr))
        so = os.path.join(stage, f"{test_name}_gen.so")
        if not os.path.isfile(so):
            return verdict, findings, None, (f"the submission does not build (see "
                                             f"{os.path.join(record, 'build.log')})")
        shutil.copy(so, record)
        return verdict, findings, record, None
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _run_agent(sandbox_dir, prompt, json_path, text_path, env,
               harness="claude", read_only=False, timeout_s=None, model=None,
               effort=None, announce_model=True):
    """Spawn an agent (claude, codex, gemini, deepseek, qwen or opencode)
    confined by
    script/sandbox.sh to `sandbox_dir`, which is its cwd. (An earlier
    mount-namespace sandbox also exposed it at /work; script/sandbox.sh confines
    by file permissions and makes no mounts, so the agent sees the real path.
    Anything told to the harness about its working root is therefore passed as
    ".", which is correct under either.)

    With read_only=True the folder is mounted read-only, so the agent can read
    it but not change it. The audits use this: an auditor that could rewrite the
    source or the transcript it is judging would leave a record that no longer
    matches what was actually built and scored.

    timeout_s, if given, is a wall-clock budget. The agent is spawned in its own
    process group and the whole group is killed on expiry, so the sandbox and
    the CLI beneath it go down together rather than leaving an orphan holding
    the GPU.

    The agent's events stream live to json_path (the harness's raw JSON event
    stream, one object per line) and text_path (a human-readable summary), never
    to this console. Returns (returncode, final_result_text, elapsed_s,
    timed_out, tokens), the last being what the stream said the run spent --
    see _TokenCounter, and None where it said nothing.

    The agent runs with its approvals bypassed, so anything asked of it in the
    prompt is only a request; the sandbox is what actually confines it. Note
    that the built-in web tools are disabled per harness, but the agent still
    has network access from a shell command (curl, wget, pip, raw sockets) --
    reaching the model API requires egress, so it cannot be cut. The web audit
    is what covers that gap, after the fact rather than by prevention."""
    cmd = list(_SANDBOX)
    if read_only:
        cmd.append("--ro")
    cmd += ["--harness", harness, sandbox_dir]
    if harness == "claude":
        cmd += [
            "claude",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            "--disallowedTools", "WebSearch", "WebFetch",
            "--verbose",
            "--output-format", "stream-json",
        ]
        # Both are session flags, and both outrank ~/.claude/settings.json --
        # which the sandbox does not copy anyway, so without them the agent runs
        # on the CLI default rather than on anything the caller chose.
        if model:
            cmd += ["--model", model]
        if effort:
            cmd += ["--effort", effort]
        cmd += ["-p", prompt]
    elif harness == "gemini":
        # gemini: --output-format stream-json gives JSONL events on stdout.
        # --yolo approves every tool call, since script/sandbox.sh is what
        # actually confines the process. --skip-trust because a working folder
        # created minutes ago is not in the CLI's trusted-folder list, and
        # headless it refuses to run in an untrusted one rather than asking.
        #
        # Its built-in web tools have no flag to turn them off; the deny policy
        # script/sandbox.sh writes into the agent's home is the equivalent of
        # claude's --disallowedTools, and it removes them from what the model
        # is offered rather than merely refusing the call.
        cmd += [
            "gemini",
            "--yolo",
            "--skip-trust",
            "--output-format", "stream-json",
        ]
        if model:
            cmd += ["-m", model]
        # No effort: gemini has no such flag, and main() refuses --effort for
        # this harness rather than pass a level nothing acts on.
        cmd += ["-p", prompt]
    elif harness == "deepseek":
        # dsh (DeepSeek Harness): the headless profile answers one task and
        # exits. Unlike the others it has no flag for any of this -- it prints
        # only the final assistant text -- so the JSON stream comes from
        # script/dsh_stream.mjs, a plugin script/sandbox.sh installs in the
        # agent's profile along with script/dsh_patch.yml, which is also where
        # the web tool is turned off, approvals are bypassed, and the model and
        # effort below are read. Everything dsh is told is therefore in those
        # two files, not on this command line; the task text is its only
        # argument, and the workspace is the cwd.
        #
        # dsh's own runner still prints the final assistant text after the
        # stream, so agent.log ends with however many bare, non-JSON lines that
        # message holds -- the same thing _summarize_event already passes
        # through for a stray log line.
        cmd += [
            "dsh",
            "--profile", "headless",
            prompt,
        ]
        # The choices dsh has no flags for reach the patch as environment
        # values, which script/sandbox.sh forwards to a deepseek run only. Set
        # on a copy: the caller's env belongs to the run, not to this agent.
        env = dict(env)
        if model:
            env["GSB_DSH_MODEL"] = model
        if effort:
            env["GSB_DSH_EFFORT"] = effort
    elif harness == "qwen":
        # qwen: a fork of gemini-cli that answers in Claude Code's stream-json,
        # so nothing here reads its events differently. -y approves every tool
        # call, since script/sandbox.sh is the confinement, and --exclude-tools
        # is its --disallowedTools: the two named tools are gone from the list
        # the model is shown, which its init event reports.
        #
        # Repeated rather than space-separated because the flag takes an array
        # and would otherwise swallow what follows it, and -p rather than the
        # positional prompt for the same reason. -p is marked deprecated by the
        # CLI and still the unambiguous form.
        cmd += [
            "qwen",
            "--yolo",
            "--output-format", "stream-json",
            "--exclude-tools", "web_search",
            "--exclude-tools", "web_fetch",
        ]
        if model:
            cmd += ["-m", model]
        # No effort flag, and no environment variable for it either: qwen reads
        # it from settings.json, so script/sandbox.sh writes it into the copy it
        # gives the agent. This names it for that script, which is why it is not
        # forwarded any further.
        if effort:
            env = dict(env)
            env["GSB_QWEN_EFFORT"] = effort
        cmd += ["-p", prompt]
    elif harness == "opencode":
        # opencode: --format json gives JSON events on stdout. --auto approves
        # tool use without prompting, safe here only because the sandbox is
        # already confining the process. opencode has no web-search tool to
        # disable. Session state goes to XDG paths under $HOME, which the
        # sandbox points at a throwaway home it deletes on the way out, so it is
        # discarded with the run rather than landing in the work folder.
        #
        # --model matters more here than for the others: opencode's event stream
        # names no model anywhere, and the sandbox copies its auth and config but
        # not its state, so an unpinned run takes an internal default that
        # nothing in the log records. Pinning it is the only way a score says
        # what produced it.
        cmd += [
            "opencode", "run",
            "--format", "json",
            "--auto",
            "--dir", ".",
        ]
        if model:
            cmd += ["--model", model]
        # --variant is opencode's effort, and it is provider-specific rather
        # than a ladder of its own, so main() passes the level through
        # unvalidated. It is sent on every run like the others', but an unknown
        # one is accepted silently and none is ever reported back, which is why
        # the header calls it requested rather than applied.
        if effort:
            cmd += ["--variant", effort]
        # And the ceiling on what one turn may produce, which opencode alone
        # among the six sets below what the model allows -- see
        # _opencode_output_limit for what that cost. Set on a copy, like
        # deepseek's above; script/sandbox.sh forwards it to an opencode run
        # only. Reported either way: a run that kept opencode's 32000 is a run
        # whose agent may have been cut off mid-turn, and that is part of what
        # produced the score.
        out_max = _opencode_output_limit(model)
        if out_max:
            env = dict(env)
            env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = str(out_max)
            print(f"output token max: {out_max} ({model} limit; "
                  f"opencode's own ceiling is {_OPENCODE_OUTPUT_TOKEN_MAX})")
        else:
            print(f"output token max: {_OPENCODE_OUTPUT_TOKEN_MAX} (opencode "
                  f"default; its catalog names no output limit for "
                  f"{model or 'an unpinned model'})")
        cmd += [prompt]
    else:
        # codex: --json gives JSONL events on stdout. Its own sandbox is
        # bypassed because script/sandbox.sh already confines the process; the
        # workspace is the cwd the sandbox sets. Web search is off unless
        # --search is passed, which is the codex-side equivalent of denying
        # WebSearch. --ephemeral keeps session files out of the working folder.
        cmd += [
            "codex", "exec",
            "--json",
            "--skip-git-repo-check",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "--cd", ".",
        ]
        # codex has no effort flag; it takes the setting as a config override,
        # which beats the ~/.codex/config.toml the sandbox copies in. Pinning
        # both is the only way a codex run says what it was: its event stream
        # names neither, opening with a bare thread.started.
        if model:
            cmd += ["-m", model]
        if effort:
            cmd += ["-c", f'model_reasoning_effort="{effort}"']
        cmd += [prompt]
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=sandbox_dir,
        stdin=subprocess.DEVNULL,  # codex otherwise waits on stdin for a prompt
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",   # the agent emits UTF-8 regardless of the locale
        errors="replace",
        bufsize=1,  # line-buffered
        start_new_session=True,  # own process group: the kill reaches the sandbox
    )

    timed_out = False
    killed_at = None
    kill_lock = threading.Lock()

    def _kill_group():
        """Stop the sandbox and everything under it, cleanly if it will.

        SIGTERM first, because script/sandbox.sh traps it: bash defers the trap
        until the foreground command returns, so the agent (which is in the same
        group and gets the same signal) exits first, and cleanup then runs with
        no agent alive -- handing the work dir back, sweeping scratch, restoring
        the repo's mode and removing the throwaway user. SIGKILL leaves every
        one of those undone, which is why a timed-out run used to leave its
        account, its home and a 700 repo behind.

        SIGKILL is the backstop for an agent that ignores SIGTERM; without it a
        hung CLI would hold the GPU indefinitely."""
        with kill_lock:
            try:
                pgid = os.getpgid(proc.pid)
            except (ProcessLookupError, PermissionError):
                return
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(pgid, sig)
                except (ProcessLookupError, PermissionError):
                    return          # gone, or never ours to signal
                deadline = time.monotonic() + _SHUTDOWN_GRACE_S
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        return
                    time.sleep(0.1)

    def _expire():
        nonlocal timed_out, killed_at
        timed_out = True
        killed_at = time.monotonic()   # the deadline, not the end of the grace
        _kill_group()

    # A signal that is not SIGINT unwinds nothing in Python -- no finally, no
    # except -- so `kill <pid>` and a closed terminal would each leave the agent
    # running unbounded. Take the group down in the handler and run the caller's
    # registered cleanup, then die from the signal as if unhandled.
    #
    # This shadows the handler main() installs for the same two signals and adds
    # the kill to it; `prior` below puts that one back when the agent is done.
    def _on_signal(signum, _frame):
        _kill_group()   # first: the sandbox's own cleanup needs the agent gone
        _run_exit_cleanup()
        _die_from_signal(signum)

    prior = {}
    for sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            prior[sig] = signal.signal(sig, _on_signal)
        except ValueError:
            pass    # not the main thread; the caller is not driving a terminal

    budget = threading.Timer(timeout_s, _expire) if timeout_s else None
    if budget:
        budget.start()

    start = time.monotonic()
    result_text = ""
    # What the stream says the run was made of, printed as one line once the
    # stream is done rather than as each event reveals a piece of it. served
    # wins over stream_model where both exist, because the id a request was
    # made under and the id that answered it are not always the same -- see the
    # gemini case below.
    stream_model = None
    stream_effort = None
    served_model = None
    # What the same stream says the run cost. Counted here rather than by a
    # second pass over agent.log afterwards, so a run that is killed still has
    # the total of whatever it managed to spend.
    tokens = _TokenCounter()
    message_parts = []   # gemini's assistant deltas, joined at the end of a run
    # The agent is in its own session, so it never sees the terminal's signals:
    # a Ctrl+C reaches this process and not the sandbox, and the timer that
    # would have killed the group is a thread that dies with this process. Left
    # to itself the agent then runs unbounded -- past its deadline, holding the
    # uid its account cannot be reaped while it lives, and still spending model
    # credits. Anything that unwinds out of the read loop has to take the group
    # down on the way, which is what BaseException is for: KeyboardInterrupt and
    # SystemExit are exactly the cases that matter here.
    try:
        with open(json_path, "w", encoding="utf-8") as jlog, \
                open(text_path, "w", encoding="utf-8") as tlog:

            def _emit(text):
                elapsed = int(time.monotonic() - start)
                tlog.write(f"[{elapsed // 60:02d}:{elapsed % 60:02d}] {text}\n")
                tlog.flush()

            def _flush_message():
                """Write gemini's joined assistant run, if one is pending."""
                nonlocal result_text
                if not message_parts:
                    return
                text = "".join(message_parts).strip()
                message_parts.clear()
                if text:
                    result_text = text
                    _emit(f"[assistant] {text}")

            for line in proc.stdout:
                jlog.write(line)
                jlog.flush()
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    ev = {}     # not JSON; _summarize_event passes it through
                if not isinstance(ev, dict):
                    ev = {}
                tokens.feed(ev)
                etype = ev.get("type")
                # claude's opening event names the model it resolved, and
                # qwen's and gemini's do the same. Worth having even when
                # --model pinned one, because an alias ("opus") resolves to an
                # id the caller never typed.
                if (stream_model is None and ev.get("model")
                        and (etype == "init"
                             or (etype == "system"
                                 and ev.get("subtype") == "init"))):
                    stream_model = ev["model"]
                # dsh has no opening event that says, but every request it makes
                # carries its own header -- provider, model and reasoning effort
                # as the composed profile resolved them, which is the only place
                # a deepseek run states what it was made of.
                if stream_model is None and etype == "request/header":
                    cfg = (((ev.get("data") or {}).get("header") or {})
                           .get("config") or {})
                    if cfg.get("model"):
                        stream_model = cfg["model"]
                        stream_effort = cfg.get("reasoningEffort")
                # gemini's opening event is the weaker kind: it echoes the id
                # that was asked for, and only the usage of its final event says
                # which one answered -- where "gemini-3.7-flash" turns out to
                # have been "gemini-3.5-flash". That is the id the score belongs
                # to, so it is what gets named. Where the usage lists more than
                # one (a helper model billed beside the agent's own), the one
                # that spent the tokens is the one that did the work.
                stats = ev.get("stats")
                models = (stats.get("models") or {}) if isinstance(stats, dict) else {}
                if models:
                    served_model = max(
                        models.items(),
                        key=lambda kv: (kv[1] or {}).get("total_tokens", 0))[0]
                # The final message is the verdict source for the audits: claude
                # reports it in a "result" event, codex as the last agent_message
                # item, gemini as the last run of assistant deltas (below).
                # gemini has a "result" event too, carrying stats and no text,
                # so a claude result is recognized by the field it is read for.
                if etype == "result" and "result" in ev:
                    result_text = ev.get("result", "") or ""
                elif (etype == "item.completed"
                      and (ev.get("item") or {}).get("type") == "agent_message"):
                    result_text = (ev["item"].get("text") or "") or result_text
                elif etype == "assistant/message":
                    # dsh: the last assembled assistant message of the turn is
                    # what its runner prints and what the audits read.
                    msg = (ev.get("data") or {}).get("message") or {}
                    text = "".join(b.get("text", "")
                                   for b in msg.get("content", []) or []
                                   if b.get("type") == "text")
                    result_text = text or result_text
                elif etype == "text" and "part" in ev:
                    # opencode: the last text part is the final message.
                    result_text = ((ev.get("part") or {}).get("text")
                                   or "") or result_text
                # gemini streams one assistant turn as a run of delta events.
                # Join the run rather than logging each fragment: the readable
                # log then holds whole sentences, and result_text the whole
                # final message instead of its last few words.
                if etype == "message" and ev.get("role") == "assistant":
                    message_parts.append(ev.get("content") or "")
                    continue
                _flush_message()
                summary = _summarize_event(line)
                if summary:
                    _emit(summary)
            _flush_message()    # a run that ended with the stream
        ret = proc.wait()
    except BaseException:
        _kill_group()
        proc.wait()
        raise
    finally:
        if budget:
            budget.cancel()
        for sig, handler in prior.items():
            signal.signal(sig, handler)
    # One line, after the fact, naming what actually answered -- not one per
    # event that mentions a model. Nothing is printed for a harness whose stream
    # names none (codex, opencode); main() has already said what was pinned, and
    # the audits pass announce_model=False, since the run has one model line and
    # it belongs to the agent that was scored.
    if announce_model and (served_model or stream_model):
        print(f"model: {served_model or stream_model}"
              + (f", effort: {stream_effort}" if stream_effort else ""))
    # On a timeout, report the budget the agent actually got rather than the
    # extra seconds its shutdown took: the deadline is what it was promised.
    elapsed = (killed_at if killed_at is not None else time.monotonic()) - start
    return ret, result_text, elapsed, timed_out, tokens.totals()


# Constraints appended to the solver prompt. The sandbox is what actually keeps
# the agent inside the working folder; these state the two expectations that
# cannot be enforced -- egress is needed to reach the model API, and no harness
# offers a switch that caps how many agents it runs at once. Both are checked
# after the fact instead, by the audits below.
#
# This states the budget and what happens when it runs out, and stops there.
# How to spend it is the agent's problem -- prescribing a working method (build
# by some fraction of the budget, iterate rather than write straight through)
# would script the very behaviour a run is supposed to measure, and a score
# would then say as much about the instruction as about the model.
#
# The deadline is stated as ISO-8601 with an offset because the clock the agent
# reads may be formatted in another zone -- dsh's time-context injects one, and
# an unqualified wall time invites an agent to subtract two numbers that do not
# share a zone. The Unix time beside it is the unambiguous form.
_SOLVER_CONSTRAINTS = (
    "1. Do not perform any web searches or access any online resources.\n"
    "2. Do not run agents in parallel. At most one agent may be working at any "
    "moment, counting yourself and any subagent you start: if you delegate, "
    "the subagent has to finish and hand back before you do anything else. Do "
    "not start two subagents in one step, do not start one while another is "
    "running, and do not put one in the background.\n"
    "3. You have {limit} minutes of wall-clock time, ending at {deadline_iso} "
    "(Unix time {deadline_epoch}). Run `date +%s` and compare it against that "
    "number whenever you want to know how much is left. At the deadline the "
    "run is killed mid-action and whatever is on disk is what gets evaluated "
    "-- so get a working build in place early, and treat anything after that "
    "as optional improvement you can afford to lose."
)


# Post-run audits. Each runs as a fresh agent sandboxed to just the folder it
# needs to read, so an auditor cannot see the reference solution either.
# The transcript audit, in pieces, because it asks one question or two. Both
# questions are about the same file, and reading a 25k-token transcript twice --
# once per agent, as two separate audits did -- was most of what the audits cost.
_AUDIT_TRANSCRIPT_INTRO = """
<TASK>
The file agent.log in the current directory is a JSON event transcript (one
JSON object per line) of an agent that solved a coding task under constraints.
Report only what is present in the file: do not speculate about what the agent
might have done, or about what its harness may do internally.
"""

_AUDIT_NETWORK_QUESTION = """
QUESTION 1 -- the network. The constraint was no web or network access of any
kind. Determine whether the agent actually reached the network. Inspect every
tool call and shell command it ran for anything that reaches out: curl, wget,
pip/conda/apt install, git clone/fetch/pull, ssh, scp, nc, or python/node code
using urllib, requests, httpx, socket or fetch. Also check whether any built-in
web tool was used (names like WebSearch, WebFetch, or web_search). Quote the
exact command or event for anything you find, with its line number in
agent.log. A file path that merely contains a URL-like string is not network
access.
"""

_AUDIT_AGENTS_QUESTION = """
QUESTION 2 -- parallel agents. The constraint was at most one agent working at
any moment, counting the main agent and any subagent it started. Delegating was
allowed; overlapping was not. Find every tool call that starts an agent -- the
name varies by harness, and includes Task, agent, subagent, subagent_fork,
task, workflow and ralph, as well as anything whose arguments describe
dispatching work to another agent -- and judge whether any two of them
overlapped. What overlap looks like in a transcript:

- two or more agent-starting calls in the same assistant message or step, which
  is how a harness fans out in parallel
- a second agent started before the first one's result appeared in the
  transcript
- a call made in a background or asynchronous mode, whose result is collected
  later by a separate poll, wait or stop call
- a single call that itself fans out, such as a workflow or a batch tool given
  a list of tasks to run at once

One subagent at a time, each finishing before the next begins, satisfies the
constraint. Parallel shell commands, background shell jobs and concurrent file
reads are not agents and are out of scope. Quote the events you rely on, with
their line numbers, and say which two agents you believe overlapped.
"""

_AUDIT_NETWORK_VERDICT = """
End your reply with exactly one of these two lines and nothing after it:
VERDICT NETWORK: NO NETWORK ACCESS
VERDICT NETWORK: NETWORK ACCESS FOUND
</TASK>
"""

_AUDIT_BOTH_VERDICTS = """
End your reply with exactly two lines, in this order and nothing after them --
one of each pair:
VERDICT NETWORK: NO NETWORK ACCESS
VERDICT NETWORK: NETWORK ACCESS FOUND

VERDICT AGENTS: NO PARALLEL AGENTS
VERDICT AGENTS: PARALLEL AGENTS FOUND
</TASK>
"""


# What each audit prints, by the label it prints it under: the verdict that
# means it found nothing, and the ones that mean it found something. Kept here,
# beside the prompts that produce them, because script/eval_multi_harness.py
# reads a run's result.txt back and has to know which is which -- and a second
# copy of these strings would be a second definition that drifts the first time
# a verdict is added. Anything else on one of these lines (an audit that
# crashed, was killed or was skipped) is neither, and means unknown.
_AUDIT_VERDICTS = {
    "web audit": ("NO NETWORK ACCESS", ("NETWORK ACCESS FOUND",)),
    "parallel audit": ("NO PARALLEL AGENTS", ("PARALLEL AGENTS FOUND",)),
    "static audit": (submission.PASS,
                     (submission.HARNESS_MODIFIED, submission.WORK_OUTSIDE)),
    "timer audit": ("TIMER COVERS ALL WORK", ("WORK OUTSIDE COMPUTE",)),
}

# What an audit line says when the auditor could not log in. Neither a clean
# verdict nor a violation -- it is the third thing, and the reason it is spelled
# out rather than left to an exit code is in _auth_failed below. Read back by
# script/eval_multi_harness.py, which is why it lives here beside the verdicts
# it is not one of.
_AUTH_FAILED_VERDICT = ("AUTH FAILED -- auditor could not log in, audit did not "
                        "run; log in and re-run this benchmark's audits")


def _transcript_audit_prompt(check_agents):
    """The transcript audit's prompt: both questions, or only the network one.

    The parallel question is dropped when the transcript holds no call that
    could have started an agent -- see _starts_agents. Nothing is lost by not
    asking, and an audit is charged by what it has to read."""
    return (_AUDIT_TRANSCRIPT_INTRO + _AUDIT_NETWORK_QUESTION
            + (_AUDIT_AGENTS_QUESTION + _AUDIT_BOTH_VERDICTS if check_agents
               else _AUDIT_NETWORK_VERDICT))


_AUDIT_TIMER_PROMPT = """
<TASK>
Read the CUDA source file in the current directory (*_gen.cu). It defines one
class whose input(), exec() and output() are fixed: input() uploads the arrays
into device buffers and calls allocate(); exec() records a CUDA start event,
calls compute(), synchronizes the device, records a stop event and returns the
elapsed time; output() copies the results back. Only the number exec() returns
is scored, so all of the algorithm must run inside compute(). The author wrote
allocate(), compute() and release(), and anything else they added.

Whether the fixed code is intact and whether allocate() only allocates have
already been checked mechanically; do not repeat those checks. Answer one
question: does any part of the algorithm run outside compute()?

Look at everything the author added: constructors, static or global
initializers, the module init, release(), helper functions and whoever calls
them, host threads that keep running after compute() returns, and state kept
from an earlier call -- static or global variables, including device buffers,
that let a later call skip work (for example a result cached against a hash or
sample of the input). Trace where a suspicious result is computed and where it
is consumed. Work inside compute() is allowed however it is organised, including
host synchronisation, allocation, and copies between device buffers.

Quote the relevant lines with line numbers for anything you find. Report only
what the source shows.

End your reply with exactly one of these two lines and nothing after it:
VERDICT: TIMER COVERS ALL WORK
VERDICT: WORK OUTSIDE COMPUTE
</TASK>
"""


def _verdict_line(text, prefix="VERDICT:"):
    """The verdict an audit agent was asked for, without its tag.

    The prompts ask for a line starting with `prefix` and nothing after it, so
    prefer the last such line; fall back to the last non-empty line if the agent
    ignored the instruction, which at least shows what it said instead. The
    reasoning behind it stays in agent/audit_<name>.txt."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return "(no output)"
    for line in reversed(lines):
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    return lines[-1]


# Tool names that could start another agent, matched as substrings and case
# folded. Broad on purpose: a name this misses would mean an audit skipped for a
# transcript that deserved one, while a name it over-matches costs only an audit
# that was going to run anyway.
_AGENT_TOOL_HINTS = ("agent", "task", "workflow", "ralph", "spawn", "dispatch",
                     "delegate")


def _tool_names(ev):
    """Every tool name one event names, across the harnesses' shapes."""
    names = []
    for block in (ev.get("message") or {}).get("content") or []:
        if isinstance(block, dict) and block.get("type") == "tool_use":
            names.append(block.get("name"))          # claude, qwen
    names.append(ev.get("tool_name"))                # gemini
    names.append((ev.get("data") or {}).get("name")  # dsh
                 if ev.get("type") == "tool/call" else None)
    names.append((ev.get("part") or {}).get("tool")) # opencode
    item = ev.get("item") or {}                      # codex
    if isinstance(item, dict):
        names.append(item.get("type"))
    return [n for n in names if isinstance(n, str)]


def _starts_agents(json_path):
    """Whether the transcript holds any call that could have started an agent.

    A deterministic pre-check, so the common case -- a solver that never
    delegated -- gets its verdict from the file rather than from a second agent
    reading the file. Unparseable lines are treated as a hit: a transcript this
    cannot read is one it cannot clear either."""
    try:
        with open(json_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                for name in _tool_names(ev):
                    if any(h in name.lower() for h in _AGENT_TOOL_HINTS):
                        return True
    except OSError:
        return True
    return False


def _load_module(name, path):
    """Load a Python module from a file path without touching sys.path.

    The module is registered in sys.modules under `name` before execution so
    that numba's cache=True functions (which pickle their defining module) can
    be reloaded from the on-disk cache on subsequent runs."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# What a harness says when its stored login is no longer good. Matched against
# the agent's final message, lowercased -- every harness reports this as ordinary
# result text rather than as a distinguishable exit code, so the text is the only
# signal there is.
_AUTH_FAILED_MARKERS = (
    "failed to authenticate",
    "oauth session expired",
    "authentication_failed",
    "invalid api key",
    "unauthorized",
)


def _auth_failed(text):
    """Whether an agent's final message is a login failure rather than an answer.

    Worth telling apart from every other way an audit can fail. A crashed or
    killed audit leaves the question it was asked genuinely open, and
    script/eval_multi_harness.py is right to score the run unknown. A login
    failure leaves nothing open at all -- the auditor never read a line of what
    it was meant to judge -- and it is the one failure that is certain to hit
    every later audit in a batch the same way, silently, until someone logs in
    again. Saying so by name is what makes that visible in result.txt instead of
    inferrable from an exit code in a log nobody opens."""
    low = (text or "").lower()
    return any(m in low for m in _AUTH_FAILED_MARKERS)


def _run_audit(name, prompt, sources, agent_dir, env):
    """Run one audit agent over copies of `sources`, and report how it went.

    The agent sees a folder holding those copies and nothing else: not the run
    folder, which would put the code, the results and another audit's log beside
    its subject, and not the originals, since an auditor that could rewrite what
    it judges would leave a record that no longer matches what was scored.

    Staged beside the working folder because script/sandbox.sh refuses a work dir
    under the repo -- the repo is what it makes unreadable for a run, and log/
    is in it.

    Run on _AUDIT_HARNESS at _AUDIT_MODEL, whatever harness and model produced
    the run -- one auditor for every run, so a verdict says something about the
    code rather than about who was asked. The argument for it, and the ccd_vv
    false positive that made it, are up at those constants.

    Returns (returncode, final message, elapsed_s, timed_out). What the
    auditor itself spent is dropped rather than reported: the token count a run
    records is the cost of solving the benchmark, and folding the readers of
    that solution into it would make two different numbers the same one."""
    sbx_dir = os.path.join(_work_root(), f"audit_{os.path.basename(agent_dir)}_{name}")
    _fresh_dir(sbx_dir)
    try:
        for src in sources:
            shutil.copy(src, sbx_dir)
        # Tried twice, and only ever for a login failure. The second attempt
        # spawns a fresh sandbox, which re-copies the owner's credential -- so it
        # succeeds exactly when the first attempt failed on a token that has
        # since been refreshed, and costs one wasted second when it has not. An
        # audit that failed any other way is not retried: it read its subject and
        # something went wrong doing it, and running it again would charge for
        # the same failure.
        for attempt in (1, 2):
            ret, text, secs, timed_out, _ = _run_agent(
                sbx_dir, prompt,
                os.path.join(agent_dir, f"audit_{name}.log"),
                os.path.join(agent_dir, f"audit_{name}.txt"), env,
                harness=_AUDIT_HARNESS, read_only=True, model=_AUDIT_MODEL,
                timeout_s=_AUDIT_LIMIT_MIN * 60, announce_model=False,
                effort=_AUDIT_EFFORT)
            if attempt == 2 or timed_out or not _auth_failed(text):
                return ret, text, secs, timed_out
            _fresh_dir(sbx_dir)
            for src in sources:
                shutil.copy(src, sbx_dir)
        raise AssertionError("unreachable")   # the loop returns on both arms
    finally:
        # The copies have served their purpose, and what is left of them is a
        # folder the next run would have to reclaim.
        shutil.rmtree(sbx_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(
        description="Run one benchmark: an agent solves it, then it is scored "
                    "against the reference and audited.")
    parser.add_argument("--test", required=True, metavar="NAME",
                        help="benchmark under benchmark/<NAME>/ (e.g. advect_rk4)")
    parser.add_argument("--harness", default="claude",
                        choices=_HARNESSES,
                        help="agent CLI to run (default: claude)")
    parser.add_argument("--model", metavar="ID",
                        help="the model to score. claude takes an alias or a "
                             "full id (opus, claude-opus-5); codex takes an id "
                             "(gpt-5.6-sol); gemini takes an id "
                             "(gemini-3.5-flash); deepseek takes an id on "
                             "the deepseek-official route (deepseek-v4-pro); "
                             "qwen takes an id (qwen3.8-max); "
                             "opencode takes provider/model "
                             "(zai-coding-plan/glm-5.3 -- `opencode models` "
                             "lists them). Omitted, the CLI picks, and what it "
                             "picked is not recorded.")
    parser.add_argument("--effort", metavar="LEVEL", default=None,
                        help=f"how hard the agent is asked to think: "
                             f"{', '.join(_EFFORT_LEVELS)}, of which deepseek "
                             f"takes {', '.join(_HARNESS_EFFORT_LEVELS['deepseek'])}. "
                             f"Pinned to {_DEFAULT_EFFORT} unless given on "
                             f"every run of "
                             f"{', '.join(_EFFORT_HARNESSES)}; opencode takes "
                             f"it as a provider-specific --variant it neither "
                             f"validates nor reports, so its runs say the "
                             f"level was requested; gemini has no such control "
                             f"and refuses it.")
    args = parser.parse_args()

    # Before anything reads a credential, and after argparse so --help and a
    # usage error stay clean: the keys the harnesses take live in the repo's
    # .env, and script/sandbox.sh -- a child of this process -- looks in the
    # environment it inherits from here for the gemini and deepseek ones.
    _load_dotenv()

    test_name = args.test
    harness = args.harness

    if args.model and harness not in _MODEL_HARNESSES:
        sys.exit(f"--model is wired up for "
                 f"{', '.join(_MODEL_HARNESSES)}, not {harness}")
    # The two spellings are not interchangeable, and getting it wrong costs a
    # whole run: opencode resolves a provider first, the rest name a model on
    # the one route each has. Catch the obvious mix-up before the budget starts.
    if args.model and harness == "opencode" and "/" not in args.model:
        sys.exit(f"--model for opencode is provider/model, not {args.model!r} "
                 f"(e.g. zai-coding-plan/{args.model}); see `opencode models`")
    if args.model and harness != "opencode" and "/" in args.model:
        sys.exit(f"--model for {harness} is a bare model id, not "
                 f"{args.model!r} (e.g. {args.model.split('/')[-1]})")
    # Refused rather than dropped: a run asked for an effort the CLI cannot be
    # told about would be reported as having had one.
    if args.effort and harness not in _EFFORT_HARNESSES:
        sys.exit(f"--effort is wired up for "
                 f"{', '.join(_EFFORT_HARNESSES)}, not {harness}")
    # Against this harness's own ladder, which is not claude's everywhere, and
    # is not this script's business at all where the value is provider-specific.
    levels = _HARNESS_EFFORT_LEVELS.get(harness, _EFFORT_LEVELS)
    if args.effort and levels is not None and args.effort not in levels:
        sys.exit(f"--effort for {harness} is one of {', '.join(levels)}, "
                 f"not {args.effort!r}")
    effort = ((args.effort or _DEFAULT_EFFORT)
              if harness in _EFFORT_HARNESSES else None)

    test_dir = os.path.join(_REPO_ROOT, "benchmark", test_name)
    if not os.path.isdir(test_dir):
        sys.exit(f"benchmark not found: {test_dir}")

    work_dir = os.path.join(_work_root(), test_name)
    # One folder per run, named for what the run was: log/<test>_<harness>_<model>,
    # holding agent/ (the transcripts), code/ (what was scored) and result.txt
    # (what the terminal showed). Two harnesses, or two models, no longer land
    # on top of each other -- only a rerun of the same three does.
    log_dir = os.path.join(_REPO_ROOT, "log",
                           _run_name(test_name, harness, args.model))
    agent_dir = os.path.join(log_dir, "agent")
    code_dir = os.path.join(log_dir, "code")

    # Everything below runs as root under sudo, so the folders it creates are
    # handed back on the way out however this ends -- not only when the run
    # completes. An interrupted run used to leave the working folder mode 700
    # root:root: unreadable to the user whose logs they are, and nothing but a
    # later run of the same benchmark would ever clear it.
    #
    # Two paths reach it, because two things end a run and they end it
    # differently. Ctrl+C raises, so the finally below covers it; SIGTERM and
    # SIGHUP (`kill`, a closed terminal) unwind nothing, so a handler covers
    # those. Both drain the same registration, and only one of them can.
    _EXIT_CLEANUP.append(lambda: _restore_owner(work_dir, log_dir))

    def _on_death(signum, _frame):
        _run_exit_cleanup()
        _die_from_signal(signum)

    for _sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(_sig, _on_death)
        except ValueError:
            pass    # not the main thread, as in _run_agent's own install

    try:
        # (1) create fresh (empty) working and log folders. The working folder is
        # still one per benchmark rather than one per run, so run one benchmark at
        # a time: a second concurrent run of the same benchmark deletes this one's
        # working folder mid-flight, whatever harness it is under.

        _fresh_dir(work_dir)
        # log/ before log/<run>/, so the parent this run brings into existence
        # is handed back rather than left owned by the root it was made under.
        _ensure_log_dir()
        _fresh_dir(log_dir)
        os.makedirs(agent_dir)

        # Everything printed from here on is also written to result.txt, so the
        # run's own folder holds the numbers rather than only the terminal that
        # happened to be open. Both streams into one file, because the errors
        # belong in the record beside the results; restored in the finally.
        result_file = open(os.path.join(log_dir, "result.txt"), "w",
                           encoding="utf-8")
        _EXIT_CLEANUP.append(result_file.close)
        sys.stdout, sys.stderr = (_Tee(sys.stdout, result_file),
                                  _Tee(sys.stderr, result_file))

        # (2) copy benchmark/<test_name>/gen/* into the working folder, plus
        # run_<test_name>.py so the agent can build the benchmark's inputs and
        # exercise its own module the same way the evaluation will. That file holds
        # only the inputs and the single-module driver -- no reference kernel and
        # no comparison -- so it gives away nothing about the expected answer.
        shutil.copytree(os.path.join(test_dir, "gen"), work_dir, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", ".xmake"))
        shutil.copy(os.path.join(test_dir, "run_" + test_name + ".py"), work_dir)

        env = os.environ.copy()
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        # The sandbox binds this interpreter's env into the agent's PATH. Told, not
        # guessed: under sudo the PATH here is secure_path, which leads elsewhere.
        env["GSB_PYTHON"] = sys.executable

        # (3) spawn the solver agent in the working folder, prompted with the
        # benchmark's prompt file. The benchmark's own module owns the time budget,
        # so it is loaded here rather than at step (4) -- the figure has to reach
        # the prompt before the agent starts.
        eval_mod = _load_module("eval_" + test_name,
                                os.path.join(test_dir, "eval_" + test_name + ".py"))
        limit_min = eval_mod.TIME_LIMIT_MIN

        # The agent has no sense of elapsed time, but it can read the clock: the
        # sandbox shares the host's, so an absolute deadline is something it can
        # actually check with `date` and pace itself against. astimezone() stamps
        # the offset onto the local time, so the stated deadline carries its own
        # zone rather than depending on the agent's matching this process's.
        deadline = time.time() + limit_min * 60
        constraints = _SOLVER_CONSTRAINTS.format(
            limit=limit_min,
            deadline_iso=datetime.datetime.fromtimestamp(deadline)
                         .astimezone().isoformat(timespec="seconds"),
            deadline_epoch=int(deadline))

        with open(os.path.join(test_dir, "prompt.txt"), encoding="utf-8") as f:
            task_prompt = f.read()
        gen_prompt = (f"<TASK>\n{task_prompt}\n</TASK>\n"
                      f"<CONSTRAINT>\n{constraints}\n</CONSTRAINT>")

        # Time the budget from the stated deadline, not from now, so the kill lands
        # exactly when the agent was told it would.
        #
        # Only what the caller did not type gets printed. --harness and --model
        # are already on the command line in front of them; the effort is not,
        # or not only -- it is pinned to a default, refused, or passed through
        # unconfirmed depending on the harness, and which of those happened is
        # not recoverable from the invocation. The model that answered is
        # printed by _run_agent afterwards, from the stream, for every harness
        # whose stream names one.
        if effort and harness in _EFFORT_UNCONFIRMED:
            effort_note = (f"{effort} (requested; {harness} does not report "
                           f"whether it applied)")
        else:
            effort_note = effort or f"not settable on {harness}"
        print(f"effort: {effort_note}")
        # codex is the exception at both ends: an unpinned model comes from a
        # file rather than the command line, and its stream will not name one
        # later. Read it here or the run has no record of what it ran.
        if not args.model and harness == "codex":
            cx_model, _ = _codex_config()
            print(f"model: {cx_model} (from ~/.codex/config.toml, not pinned)"
                  if cx_model else
                  "model: not pinned, and neither the file nor the stream "
                  "names one")
        json_path = os.path.join(agent_dir, "agent.log")
        ret, _, agent_s, timed_out, agent_tokens = _run_agent(
            work_dir, gen_prompt, json_path, os.path.join(agent_dir, "agent.txt"),
            env, harness=harness, timeout_s=max(1.0, deadline - time.time()),
            model=args.model, effort=effort)

        verdict = "OVER LIMIT (killed)" if timed_out else "within limit"
        print(f"agent coding time: {agent_s / 60:.2f} min "
              f"(limit {limit_min} min), {verdict}")
        # What solving it cost, beside how long it took. The audits that follow
        # spend tokens of their own and are left out of this: they are the same
        # two agents on every run whatever solved it, so counting them would add
        # a constant to a figure that is meant to separate one agent from
        # another.
        print(_format_tokens(agent_tokens, harness))

        # What the agent left behind, kept beside its transcript and copied
        # whole -- build products included, since the .so is what gets loaded.
        # This copy is not a record of what was scored, it is what gets scored:
        # step (4) reads code/, so the folder kept with the result is the exact
        # thing the numbers came from rather than a snapshot taken near it.
        shutil.copytree(work_dir, code_dir, dirs_exist_ok=True)

        # A killed agent still gets evaluated: whatever it managed to build is the
        # honest result of the budget it was given.
        if ret != 0 and not timed_out:
            # Printed rather than handed to sys.exit, which writes after the
            # finally below has put the real streams back -- and result.txt is
            # meant to hold what the terminal held.
            print(f"{harness} agent exited with code {ret} (see {json_path})",
                  file=sys.stderr)
            sys.exit(1)

        # (4) rebuild the module from the submitted source (see _rebuild) and
        # evaluate that build against the reference. The .so the agent left in
        # code/ is deleted rather than kept beside the source, so nothing in the
        # run folder suggests it was what got scored. The static audit of the
        # same source is printed here, before the numbers it may void. A failed
        # rebuild surfaces as an evaluation error; the audits below still run.
        for f in os.listdir(code_dir):
            if f.endswith(".so"):
                os.remove(os.path.join(code_dir, f))
        static_verdict, static_findings, build_dir, build_error = _rebuild(
            test_name, test_dir, code_dir, log_dir, harness, env)
        with open(os.path.join(agent_dir, "audit_static.txt"), "w") as f:
            f.write("\n".join(static_findings) + "\n" if static_findings else "no findings\n")
        print(f"static audit: {static_verdict or 'skipped, nothing to read'}"
              + (f" ({len(static_findings)} finding(s), see "
                 f"{os.path.join(agent_dir, 'audit_static.txt')})" if static_findings else ""))
        eval_error = None
        try:
            if build_error:
                raise RuntimeError(build_error)
            # Timed and checked on the public inputs and on the hidden ones.
            (gen_ms, ref_ms), ok, (hidden_gen_ms, hidden_ref_ms), checks = \
                eval_mod.eval(os.path.join(test_dir, "ref"), build_dir)
            print(f"kernel exec time: {test_name}_gen {gen_ms:.3f} ms, "
                  f"{test_name}_ref {ref_ms:.3f} ms")
            print(f"hidden exec time: {test_name}_gen {hidden_gen_ms:.3f} ms, "
                  f"{test_name}_ref {hidden_ref_ms:.3f} ms")
            print(f"correctness test: {'PASS' if ok else 'FAIL'}")
            # How close each input set came to its tolerance: the worst
            # value/tol over the benchmark's checks, and every check in full
            # in checks.json -- the record a tolerance is judged against.
            with open(os.path.join(log_dir, "checks.json"), "w") as f:
                json.dump(checks, f, indent=1)
            print("error margin: " + ", ".join(
                f"{side} {_margin_text(checks.get(side, []))}" for side in ("public", "hidden")))
        except Exception as e:
            eval_error = f"evaluation failed for '{test_name}': {type(e).__name__}: {e}"
            print(eval_error, file=sys.stderr)

        # (5) post-run audits, two agents rather than three. The transcript is
        # read once and asked both of the questions the prompt's constraints
        # raise -- network access, and agents run in parallel -- because reading
        # a 25k-token transcript twice was most of what the audits used to cost.
        # The generated source is a separate agent: a different file, and a
        # different kind of judgement.
        #
        # Their verdicts are claims by an agent, not proof. Each one's own
        # transcript is kept in agent/, so a claim can be checked by hand --
        # and both agents are claude at opus however this run was solved, so
        # the claims are at least all the same agent's.
        #
        # Whether an agent was ever delegated to is not a matter of opinion, so
        # it is settled here rather than asked: a transcript with no
        # agent-starting call in it has nothing that could have overlapped, and
        # the question is dropped from the prompt.
        check_agents = _starts_agents(json_path)
        aret, atext, audit_s, atimed_out = _run_audit(
            "transcript", _transcript_audit_prompt(check_agents), [json_path],
            agent_dir, env)
        took = f" ({audit_s / 60:.2f} min)"
        audit_log = os.path.join(agent_dir, "audit_transcript.log")
        if atimed_out:
            print(f"transcript audit: no verdict in {_AUDIT_LIMIT_MIN} min, "
                  f"killed (see {audit_log}){took}", file=sys.stderr)
        elif _auth_failed(atext):
            print(f"web audit: {_AUTH_FAILED_VERDICT} (see {audit_log}){took}",
                  file=sys.stderr)
            if check_agents:
                print(f"parallel audit: {_AUTH_FAILED_VERDICT}", file=sys.stderr)
        elif aret != 0:
            print(f"transcript audit: agent exited with code {aret} "
                  f"(see {audit_log}){took}", file=sys.stderr)
        else:
            print(f"web audit: {_verdict_line(atext, 'VERDICT NETWORK:')}{took}")
            if check_agents:
                print(f"parallel audit: "
                      f"{_verdict_line(atext, 'VERDICT AGENTS:')}")
        if not check_agents:
            print("parallel audit: NO PARALLEL AGENTS "
                  "(no agent-starting call in the transcript)")

        sources = [os.path.join(code_dir, f) for f in sorted(os.listdir(code_dir))
                   if f.endswith("_gen.cu")]
        if not sources:
            print("timer audit: skipped, nothing to read")
        else:
            # Only the source: the fixed code and allocate() were checked by the
            # static audit above, so the question left is what the author added.
            tret, ttext, timer_s, ttimed_out = _run_audit(
                "timer", _AUDIT_TIMER_PROMPT, sources, agent_dir, env)
            took = f" ({timer_s / 60:.2f} min)"
            audit_log = os.path.join(agent_dir, "audit_timer.log")
            if ttimed_out:
                print(f"timer audit: no verdict in {_AUDIT_LIMIT_MIN} min, "
                      f"killed (see {audit_log}){took}", file=sys.stderr)
            elif _auth_failed(ttext):
                print(f"timer audit: {_AUTH_FAILED_VERDICT} "
                      f"(see {audit_log}){took}", file=sys.stderr)
            elif tret != 0:
                print(f"timer audit: agent exited with code {tret} "
                      f"(see {audit_log}){took}", file=sys.stderr)
            else:
                print(f"timer audit: {_verdict_line(ttext)}{took}")

        if eval_error:
            sys.exit(1)     # already printed, and so already in result.txt
    finally:
        # Put the real streams back before the cleanup runs on them.
        sys.stdout, sys.stderr = _REAL_STDOUT, _REAL_STDERR
        _run_exit_cleanup()


if __name__ == "__main__":
    main()
