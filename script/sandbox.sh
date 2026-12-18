#!/usr/bin/env bash
#
# Run a command as a throwaway unprivileged user, confined by file permissions
# instead of mount namespaces -- for hosts where bubblewrap cannot create a user
# namespace (RunPod, Vast, and container platforms generally, which run with a
# seccomp profile and without CAP_SYS_ADMIN).
#
#   script/sandbox.sh [--ro] [--harness claude|codex|gemini|deepseek|qwen|opencode] \
#                         <work_dir> <command> [args...]
#
# Must run as root -- locally that means running the harness under
# sudo -E env "PATH=$PATH", since sudo's secure_path hides the active python and
# the CUDA toolchain --
# and <work_dir> must be OUTSIDE the repo: confinement works
# by making the repo unreadable (mode 700) to the agent's uid, and a directory
# the agent cannot traverse cannot hold one it can. eval_single_harness.py --sandbox dac
# uses the sibling directory <repo>_wkdir; GSB_WORK_ROOT overrides it.
#
# What it enforces -- and verifies before launching anything, failing closed:
#   * the agent runs as a user created for this run and deleted afterwards
#   * benchmark/<name>/ref and .git are unreadable to that user
#   * work dirs left by earlier runs are reclaimed, so one task cannot read
#     another task's generated code
#   * only the selected harness's credentials are copied into the agent's home,
#     and the only keys forwarded from the environment are GEMINI_API_KEY and
#     DEEPSEEK_API_KEY, each only to the harness it belongs to -- the two that
#     read a key from the environment rather than from a credential file
#   * the environment is rebuilt from scratch, so host secrets (a pod's API key)
#     are not inherited by the agent
#
# Weaker than script/sandbox.sh, deliberately and in ways worth stating: /usr is
# not read-only (the agent merely cannot write it), $HOME is a real directory
# rather than a discarded tmpfs, and /tmp is shared with the rest of the
# container -- TMPDIR points into the agent's home, but nothing stops it writing
# /tmp by absolute path. The guarantee here is "nothing readable", not "nothing
# present", so it is only as good as the checks below.
#
# And one thing the agent's home is now allowed to send back out: a refreshed
# OAuth credential, so that a long run does not spend the owner's login and
# leave every run after it unable to authenticate. That file was writable by the
# agent, which makes it the single place this script trusts something the agent
# could have touched. save_credentials() is where that trust is bounded, and the
# comment above it says by what.
set -euo pipefail

RO=0
HARNESS=claude
while true; do
    case "${1:-}" in
        --ro)      RO=1; shift ;;
        --harness) HARNESS="${2:-}"; shift 2 ;;
        *)         break ;;
    esac
done
case "$HARNESS" in
    claude|codex|gemini|deepseek|qwen|opencode) ;;
    *) echo "sandbox: unknown harness '$HARNESS'" >&2; exit 2 ;;
esac
if [ $# -lt 2 ]; then
    echo "usage: $0 [--ro] [--harness claude|codex|gemini|deepseek|qwen|opencode]" \
         "<work_dir> <command> [args...]" >&2
    exit 2
fi
if [ "$(id -u)" -ne 0 ]; then
    echo "sandbox: must run as root -- it creates a throwaway user for the agent" \
         "and drops to it. Run the harness under sudo:" >&2
    echo "  sudo -E env \"PATH=\$PATH\" python script/eval_single_harness.py --test <name>" >&2
    echo "  (env PATH=...: sudo's secure_path would otherwise hide the active" >&2
    echo "   python and the CUDA toolchain)" >&2
    exit 1
fi
for t in setpriv useradd userdel; do
    command -v "$t" >/dev/null || { echo "sandbox: '$t' not found" >&2; exit 1; }
done

WORK="$(realpath "$1")"; shift
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -d "$WORK" ] || { echo "sandbox: no such work dir: $WORK" >&2; exit 1; }
case "$WORK/" in
    "$REPO"/*) echo "sandbox: work dir must be outside the repo ($REPO)," \
                    "which is made unreadable to the agent" >&2; exit 1 ;;
esac
WORK_ROOT="$(dirname "$WORK")"
WORK_OWNER="$(stat -c '%u:%g' "$WORK")"

cd /            # the repo is about to become unreadable; do not stand in it

# The repo's mode is restored on exit, so a run does not permanently relax or
# tighten a checkout you keep. The harness kills the whole process group on
# timeout, which no trap survives, so the original mode is stashed outside the
# repo: a later run reads the stash rather than mistaking 700 for the original.
MODE_STASH="/var/tmp/gsb-repo-mode.$(id -u).$(printf '%s' "$REPO" | md5sum | cut -c1-12)"
if [ -f "$MODE_STASH" ]; then
    REPO_MODE="$(cat "$MODE_STASH")"
else
    REPO_MODE="$(stat -c %a "$REPO")"
    printf '%s' "$REPO_MODE" > "$MODE_STASH"
fi

AGENT="gsbagent$$"
AGENT_HOME="/home/$AGENT"

# Credentials the agent may legitimately have rewritten, as agent-side path
# followed by the owner-side path it came from. Filled in by the per-harness arm
# below, and empty for a harness whose login is a static key.
#
# An OAuth login is not a constant. The CLI refreshes its access token on use
# and the provider rotates the refresh token when it does, which retires the one
# that was presented -- so the copy handed to a sandbox is spent the moment a
# long run refreshes inside it, and the owner's file is left holding a token the
# provider will no longer honour. The next run then cannot authenticate at all.
# That is not hypothetical: a 45-minute apic solve burned its credential and
# both post-run audits died on "OAuth session expired and could not be
# refreshed" thirty seconds later, so the run was scored with no audit coverage.
#
# Carrying the refreshed file back out is what keeps a login usable across runs.
# It is also the one thing a sandboxed agent leaves behind, and it was writable
# by that agent, so save_credentials below copies it back only if it still looks
# like the credential it replaced -- see the checks there.
WRITEBACK_SRC=(); WRITEBACK_DST=()

# Copy a refreshed credential back to the owner, if it is still a credential.
#
# The agent ran as a user with write access to this file, so its contents are
# not trusted on the strength of where they came from. What is checked, in
# order: both files exist; they actually differ, or there is nothing to carry
# back; the size is plausible; it parses as JSON; and it has the same structure,
# key for key and all the way down, as the credential it would replace, with
# every secret still filled in. Those last two are what stop a rewritten file
# from becoming the owner's login, and they cost nothing -- a token refresh
# changes values in place and never the structure around them.
#
# The copy is staged beside the destination and moved into place, so a crash
# mid-write cannot leave the owner with half a credential and no way back in.
save_credentials() {
    [ "${#WRITEBACK_SRC[@]}" -gt 0 ] || return 0
    [ -n "${PY:-}" ] || return 0
    local i src dst tmp
    for i in "${!WRITEBACK_SRC[@]}"; do
        src="${WRITEBACK_SRC[$i]}"; dst="${WRITEBACK_DST[$i]}"
        [ -f "$src" ] && [ -f "$dst" ] || continue
        # Whether a refresh happened is a question about content, not about
        # timestamps: the copy handed to the agent is made with plain cp, so it
        # is newer than the owner's file on every run, refreshed or not. An
        # mtime test here would therefore rewrite the owner's credential after
        # every single run -- always with the same bytes, but a credential is
        # not a file to rewrite for no reason.
        cmp -s "$src" "$dst" && continue
        [ "$(stat -c %s "$src" 2>/dev/null || echo 0)" -gt 0 ] || continue
        [ "$(stat -c %s "$src" 2>/dev/null || echo 0)" -le 1048576 ] || continue
        "$PY" -c '
import json, sys

def skeleton(o):
    """The structure of a credential with none of its secrets: every key, at
    every depth, mapped to the kind of thing it held rather than to what it
    held. A refresh rewrites values in place -- a new access token, a later
    expiry -- and leaves this untouched, so two files with the same skeleton
    differ only where a refresh is allowed to differ.

    Compared at every level and not just the top, because the top alone is not a
    check at all: {"claudeAiOauth": {}} has the same one key as a real
    credential and none of what makes it one, and would replace a working login
    with an empty shell of the right shape."""
    if isinstance(o, dict):
        return {k: skeleton(v) for k, v in o.items()}
    if isinstance(o, list):
        return "list"       # scopes may legitimately gain or lose an entry
    return type(o).__name__

def filled(new, old):
    """Whether every secret the owner had is still a non-empty string.

    skeleton() cannot see this: "" and a token are both str. A credential whose
    tokens have been blanked would pass the shape check and lock the owner out
    exactly as thoroughly as a deleted file."""
    if isinstance(old, dict):
        return all(filled(new[k], v) for k, v in old.items())
    if isinstance(old, str) and old:
        return isinstance(new, str) and bool(new)
    return True

try:
    with open(sys.argv[1]) as f: new = json.load(f)
    with open(sys.argv[2]) as f: old = json.load(f)
except Exception:
    raise SystemExit(1)
if not isinstance(new, dict) or not isinstance(old, dict):
    raise SystemExit(1)
# A CLI update that adds a field would fail this and be skipped rather than
# saved -- the run still works, the next one starts from the file the owner
# already had, and the message below says so. Refusing an unfamiliar credential
# is the safe way round; accepting one on the strength of a matching top-level
# key is not. (No apostrophes in here: this block is inside a single-quoted
# shell string.)
raise SystemExit(0 if skeleton(new) == skeleton(old) and filled(new, old) else 1)
' "$src" "$dst" 2>/dev/null || {
            echo "sandbox: $src is not the credential it replaced; not saved" >&2
            continue
        }
        tmp="$dst.gsb-new.$$"
        if cp "$src" "$tmp" 2>/dev/null; then
            chmod 600 "$tmp" 2>/dev/null || true
            chown --reference="$dst" "$tmp" 2>/dev/null || true
            mv -f "$tmp" "$dst" 2>/dev/null || rm -f "$tmp" 2>/dev/null || true
        else
            rm -f "$tmp" 2>/dev/null || true
        fi
    done
}

cleanup() {
    local rc=$?
    # Nothing of the agent's may outlive this script. On the ordinary path the
    # agent has already exited; on a TERM it may not have, and `userdel` refuses
    # a user that still owns a process -- which is exactly how an orphan used to
    # become permanent, holding its uid against every later run's reaping.
    if [ -n "${AGENT_UID:-}" ]; then
        pkill -9 -u "$AGENT_UID" 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            pgrep -u "$AGENT_UID" >/dev/null 2>&1 || break
            sleep 0.2
        done
    fi
    # Hand the results back to whoever owned the work dir, and take read access
    # away from the (now deleted) agent uid, so a later run cannot reach it.
    chown -R "$WORK_OWNER" "$WORK" 2>/dev/null || true
    chmod -R go-rwx "$WORK" 2>/dev/null || true
    sweep_agent_tmp
    chmod "$REPO_MODE" "$REPO" 2>/dev/null || true
    rm -f "$MODE_STASH" 2>/dev/null || true
    # Before userdel -r, which takes the agent's home and the refreshed
    # credential in it with the account.
    save_credentials
    userdel -r "$AGENT" 2>/dev/null || true
    exit $rc
}
trap cleanup EXIT INT TERM

# An agent writes to /tmp by absolute path whatever TMPDIR says, and what it
# leaves there is mode 644 under the usual umask -- readable by the next run's
# agent, which is one task reading another's generated kernel. Scratch is
# therefore swept per uid, and swept for EVERY earlier agent below rather than
# only for this run's: the on-exit sweep does not run when a run ends in SIGKILL
# (no trap survives it), and uids are not reliably recycled, so a later agent's
# own sweep would never name the uid that left the files.
sweep_uid_tmp() {
    [ -n "${1:-}" ] || return 0
    find /tmp /var/tmp /dev/shm -xdev -mindepth 1 -uid "$1" -delete 2>/dev/null || true
}

# Every gsbagent account on the system belongs to an earlier run -- this run's is
# created below -- so reap all of them, scratch included.
#
# Killing first is what makes that possible. A harness that died without killing
# its own process group (Ctrl+C, a closed terminal, a crash) leaves the agent
# running: it holds its uid, so `userdel` refuses it and the account survives
# every later run, and the agent itself keeps going long past its deadline. The
# previous form of this loop skipped any user that still had processes, which
# made an orphan permanent instead of transient.
while IFS=: read -r name _ uid _; do
    case "$name" in gsbagent*) ;; *) continue ;; esac
    [ -n "$uid" ] || continue
    pkill -9 -u "$uid" 2>/dev/null || true
    for _ in 1 2 3 4 5; do            # let the kernel reap before userdel
        pgrep -u "$uid" >/dev/null 2>&1 || break
        sleep 0.2
    done
    sweep_uid_tmp "$uid"
    userdel -r "$name" 2>/dev/null || true
done < /etc/passwd

# A home whose account is already gone -- a userdel that failed, or a kill
# between useradd and the rest. Nothing else will remove it, its uid gets handed
# to a later agent, and it holds a copy of the harness credentials.
for h in /home/gsbagent*; do
    [ -d "$h" ] || continue
    getent passwd "$(basename "$h")" >/dev/null 2>&1 || rm -rf "$h"
done

useradd -m -d "$AGENT_HOME" -s /bin/bash "$AGENT"
AGENT_UID="$(id -u "$AGENT")"
AGENT_GID="$(id -g "$AGENT")"
as_agent() { setpriv --reuid "$AGENT_UID" --regid "$AGENT_GID" --clear-groups -- "$@"; }

# This run's own scratch, swept on the way in as well: useradd may hand back a
# uid an earlier run used, and anything still carrying it is already owned by
# the agent about to start. cleanup() sweeps again on the way out, for the runs
# that get to exit normally; the reap loop above is what covers the ones that do
# not.
sweep_agent_tmp() { sweep_uid_tmp "${AGENT_UID:-}"; }
sweep_agent_tmp

# Whose toolchain and credentials to use. Under sudo, $HOME is /root and PATH is
# sudo's secure_path, so neither points at the CLIs, xmake or the venv -- they
# live in the invoking user's home. In a container run as root there is no
# SUDO_USER and $HOME is already the right home.
OWNER="${SUDO_USER:-}"
if [ -n "$OWNER" ]; then
    OWNER_HOME="$(getent passwd "$OWNER" | cut -d: -f6)"
else
    OWNER_HOME="$HOME"
fi
[ -n "$OWNER_HOME" ] || { echo "sandbox: cannot determine the owner's home" >&2; exit 1; }
EXTRA_PATH="$OWNER_HOME/.local/bin:$OWNER_HOME/.opencode/bin:/opt/venv/bin:/usr/local/cuda/bin"
for d in $(ls -d /usr/local/cuda-*/bin 2>/dev/null | sort -Vr); do
    EXTRA_PATH="$EXTRA_PATH:$d"
done
# nvm keeps node and anything installed with it under a per-version directory
# that is only on PATH once nvm's shell hook has run -- which it has not here,
# where PATH is either sudo's or the caller's. Newest first, so a fallback
# lands on the same node the caller would have got.
for d in $(ls -d "$OWNER_HOME"/.nvm/versions/node/*/bin 2>/dev/null | sort -Vr); do
    EXTRA_PATH="$EXTRA_PATH:$d"
done
find_tool() { PATH="$PATH:$EXTRA_PATH" command -v "$1" 2>/dev/null; }

# --- what the agent must be able to reach --------------------------------
# Make a path readable and its ancestors traversable, without making any
# ancestor listable: o+x opens the door, o+r would show what is behind it.
allow_path() {
    local p="$1" d
    [ -e "$p" ] || return 0
    d="$(dirname "$p")"
    while [ "$d" != "/" ] && [ -n "$d" ]; do
        chmod o+x "$d" 2>/dev/null || true
        d="$(dirname "$d")"
    done
    chmod -R o+rX "$p" 2>/dev/null || true
}

# GSB_PYTHON is set by eval_single_harness.py to its own interpreter. Guessing would be
# wrong here: sudo's secure_path leads to /usr/bin/python3, which is not the env
# the extensions are built against, and the xmake.lua probes would import a
# pybind11 that is not there.
PY="${GSB_PYTHON:-$(find_tool python3 || find_tool python || true)}"
[ -n "$PY" ] || { echo "sandbox: no python on PATH" >&2; exit 1; }
PY_PREFIX="${CONDA_PREFIX:-$("$PY" -c 'import sys; print(sys.prefix)')}"
allow_path "$PY_PREFIX"

XMAKE="$(find_tool xmake)" || { echo "sandbox: xmake not found" >&2; exit 1; }
XMAKE_DIR="$(dirname "$(readlink -f "$XMAKE")")"
allow_path "$(readlink -f "$XMAKE")"
allow_path "$XMAKE_DIR"
allow_path "${XMAKE_PROGRAM_DIR:-$OWNER_HOME/.local/share/xmake}"

NVCC="$(find_tool nvcc)" || { echo "sandbox: nvcc not found" >&2; exit 1; }
CUDA_BIN="$(dirname "$(readlink -f "$NVCC")")"
allow_path "$(dirname "$CUDA_BIN")"

# The selected harness only. The others stay unreadable, as do their
# credentials, which live in $HOME dirs created mode 700.
#
# CRED_SRC/CRED_DST is the harness's login state: every entry must exist, and
# each is copied into the agent's home. CRED_OPT_SRC/CRED_OPT_DST is copied the
# same way but only when present -- for a harness whose configuration is
# optional because the credential can instead arrive through the environment.
HARNESS_PATH=""
HARNESS_BIN="$HARNESS"      # the name the agent invokes, when it differs
NODE=""                     # the interpreter to bring along, for a JS harness
CRED_OPT_SRC=(); CRED_OPT_DST=()
case "$HARNESS" in
    claude)
        HB="$(find_tool claude)"
        allow_path "$HB"; allow_path "$(dirname "$(readlink -f "$HB")")"
        HARNESS_PATH="$(dirname "$HB"):"
        CRED_SRC=("$OWNER_HOME/.claude.json" "$OWNER_HOME/.claude/.credentials.json")
        CRED_DST=("$AGENT_HOME/.claude.json" "$AGENT_HOME/.claude/.credentials.json")
        # The token file only. ~/.claude.json is settings and session history,
        # which the agent has no business writing back into the owner's.
        WRITEBACK_SRC=("$AGENT_HOME/.claude/.credentials.json")
        WRITEBACK_DST=("$OWNER_HOME/.claude/.credentials.json")
        CRED_HINT="run 'claude' once and log in first" ;;
    opencode)
        HB="$(find_tool opencode)"
        OC_DIR="$(dirname "$HB")"
        allow_path "$(dirname "$OC_DIR")"
        HARNESS_PATH="$OC_DIR:"
        CRED_SRC=("$OWNER_HOME/.local/share/opencode/auth.json"
                  "$OWNER_HOME/.config/opencode/opencode.jsonc")
        CRED_DST=("$AGENT_HOME/.local/share/opencode/auth.json"
                  "$AGENT_HOME/.config/opencode/opencode.jsonc")
        # auth.json only: opencode.jsonc is configuration, and JSONC at that.
        WRITEBACK_SRC=("$AGENT_HOME/.local/share/opencode/auth.json")
        WRITEBACK_DST=("$OWNER_HOME/.local/share/opencode/auth.json")
        CRED_HINT="run 'opencode' once and log in first" ;;
    gemini)
        HB="$(find_tool gemini)"
        # A node script rather than a binary, so two things the other harnesses
        # do not need: the interpreter its shebang looks up on PATH, and the
        # package directory it loads its own chunks and native modules from.
        NODE="$(find_tool node)" \
            || { echo "sandbox: node not found -- gemini is a node script" >&2; exit 1; }
        GEMINI_PKG="$(dirname "$(dirname "$(readlink -f "$HB")")")"
        allow_path "$(readlink -f "$NODE")"
        allow_path "$GEMINI_PKG"
        HARNESS_PATH="$(dirname "$HB"):"
        # gemini logs in either by key or by OAuth, so neither file is required
        # on its own -- but one of the two ways has to be there, or the run
        # fails a call into the budget rather than here. The key is the one
        # secret this script forwards (see the env below); the OAuth files are
        # copied like any other harness's credentials.
        CRED_SRC=()
        CRED_OPT_SRC=("$OWNER_HOME/.gemini/oauth_creds.json"
                      "$OWNER_HOME/.gemini/google_accounts.json"
                      "$OWNER_HOME/.gemini/settings.json")
        CRED_OPT_DST=("$AGENT_HOME/.gemini/oauth_creds.json"
                      "$AGENT_HOME/.gemini/google_accounts.json"
                      "$AGENT_HOME/.gemini/settings.json")
        # The refreshed token, not the account list or the settings.
        WRITEBACK_SRC=("$AGENT_HOME/.gemini/oauth_creds.json")
        WRITEBACK_DST=("$OWNER_HOME/.gemini/oauth_creds.json")
        if [ -z "${GEMINI_API_KEY:-}" ] \
           && [ ! -r "$OWNER_HOME/.gemini/oauth_creds.json" ]; then
            echo "sandbox: gemini has no credential -- put GEMINI_API_KEY in the" \
                 "repo's .env, or run 'gemini' once and log in" >&2
            exit 1
        fi
        # gemini has no --disallowedTools, so its built-in web tools are taken
        # away by policy instead. Written here rather than copied from the
        # invoking user's ~/.gemini/policies, so it holds whatever that says:
        # a user-tier deny outranks the built-in defaults, applies in every
        # approval mode (yolo included), and drops the tool from what the model
        # is shown at all. This is the gemini-side equivalent of the flag
        # eval_single_harness.py passes claude.
        mkdir -p "$AGENT_HOME/.gemini/policies"
        cat > "$AGENT_HOME/.gemini/policies/no-web.toml" <<'POLICY'
# Written by script/sandbox.sh -- the benchmark forbids web access.
[[rule]]
toolName = "google_web_search"
decision = "deny"
priority = 999

[[rule]]
toolName = "web_fetch"
decision = "deny"
priority = 999
POLICY
        ;;
    qwen)
        HB="$(find_tool qwen)"
        # Another node script, so the same two things gemini needs: the
        # interpreter its shebang looks up on PATH, and its package directory.
        NODE="$(find_tool node)" \
            || { echo "sandbox: node not found -- qwen is a node script" >&2; exit 1; }
        # One dirname, not gemini's two: qwen's entry point sits at the root
        # of its package rather than inside a bundle/ under it, so the extra
        # step would open the whole @qwen-code scope instead.
        QWEN_PKG="$(dirname "$(readlink -f "$HB")")"
        allow_path "$(readlink -f "$NODE")"
        allow_path "$QWEN_PKG"
        HARNESS_PATH="$(dirname "$HB"):"
        # qwen keeps its login IN ~/.qwen/settings.json -- an auth type, a key
        # and a base URL, all in the file that also carries every other setting
        # -- or, for a qwen-oauth login, in oauth_creds.json beside it. Neither
        # is required on its own, but one of them has to be there: under env -i
        # a run with neither reaches no API at all.
        #
        # That the credential and the settings are one file is why this arm
        # copies what the claude arm deliberately does not. The cost is the
        # familiar trap -- a model or an effort pinned in the invoking user's
        # settings comes along -- which is exactly why eval_single_harness.py
        # passes -m on every run and why the effort below is written over
        # whatever came with the copy.
        CRED_SRC=()
        CRED_OPT_SRC=("$OWNER_HOME/.qwen/settings.json"
                      "$OWNER_HOME/.qwen/oauth_creds.json")
        CRED_OPT_DST=("$AGENT_HOME/.qwen/settings.json"
                      "$AGENT_HOME/.qwen/oauth_creds.json")
        # settings.json is deliberately excluded: the effort pinned into the
        # copy just below is this benchmark's, and writing it back would leave
        # it in the owner's settings for every later run.
        WRITEBACK_SRC=("$AGENT_HOME/.qwen/oauth_creds.json")
        WRITEBACK_DST=("$OWNER_HOME/.qwen/oauth_creds.json")
        if [ ! -r "$OWNER_HOME/.qwen/settings.json" ] \
           && [ ! -r "$OWNER_HOME/.qwen/oauth_creds.json" ]; then
            echo "sandbox: qwen has no credential -- run 'qwen' once and log in" >&2
            exit 1
        fi
        ;;
    deepseek)
        # dsh is `#!/usr/bin/env node` over a package that resolves its whole
        # plugin tree out of its own node_modules, so the agent needs the
        # package directory and a node to run it -- neither is on the PATH the
        # sandbox builds, so both are linked into the agent's private bin below.
        HARNESS_BIN=dsh
        HB="$(find_tool dsh)"
        DSH_LIB="$(readlink -f "$HB")"                       # .../dsh/lib/bin.js
        DSH_PKG="$(dirname "$(dirname "$DSH_LIB")")"         # .../@deepseek-ai/dsh
        # Prefer the node dsh was installed against -- <prefix>/bin/node beside
        # <prefix>/lib/node_modules/@deepseek-ai/dsh -- over whatever PATH
        # resolves. A machine can carry more than one, and a distro's own node
        # is routinely too old to parse a modern launcher.
        NODE="$(dirname "$(dirname "$(dirname "$(dirname "$DSH_PKG")")")")/bin/node"
        [ -x "$NODE" ] || NODE="$(find_tool node)" \
            || { echo "sandbox: node not found; dsh needs one" >&2; exit 1; }
        allow_path "$DSH_PKG"
        allow_path "$(readlink -f "$NODE")"
        HARNESS_PATH="$(dirname "$HB"):"
        # No required file: dsh resolves DEEPSEEK_API_KEY from the launching
        # environment first, then $DSH_HOME/.credentials.yaml, then
        # $DSH_HOME/.env. Any one of the three is a login; demand at least one,
        # and carry whichever files exist across.
        #
        # ~/.dsh/settings.yaml is deliberately NOT among them. It is a layer over
        # the composed profile -- an agent-default-model section there is exactly
        # what the dsh web Models page writes, and it would win over the model
        # script/dsh_patch.yml pins, so a run's model would depend on host state
        # nothing records. What a benchmark run is composed of belongs in this
        # repo; the key is the one thing that cannot.
        CRED_SRC=()
        CRED_OPT_SRC=("$OWNER_HOME/.dsh/.credentials.yaml"
                      "$OWNER_HOME/.dsh/.env")
        CRED_OPT_DST=("$AGENT_HOME/.dsh/.credentials.yaml"
                      "$AGENT_HOME/.dsh/.env")
        if [ -z "${DEEPSEEK_API_KEY:-}" ] \
           && [ ! -r "$OWNER_HOME/.dsh/.credentials.yaml" ] \
           && [ ! -r "$OWNER_HOME/.dsh/.env" ]; then
            echo "sandbox: no DeepSeek credential found; put DEEPSEEK_API_KEY in" \
                 "the repo's .env, or store a key in ~/.dsh/.credentials.yaml" >&2
            exit 1
        fi
        # The agent gets its own harness home, so the sessions dsh writes are
        # discarded with the run rather than landing in the work folder or in
        # the owner's ~/.dsh. dsh scaffolds a missing profile itself (package
        # manifest plus the flat module fallback symlinked at the installation),
        # offline; what it will not write is this benchmark's own patch layer,
        # which turns the web tool off, gives a bash call a build-sized budget,
        # pins the model and the reasoning effort, and inserts the plugin that
        # streams the session log to stdout.
        mkdir -p "$AGENT_HOME/.dsh/profiles/headless/gsb-stream"
        cp "$REPO/script/dsh_patch.yml" \
           "$AGENT_HOME/.dsh/profiles/headless/cordis.patch.yml"
        # The stream plugin is installed as a package of its own, manifest and
        # all, rather than as a loose module beside the patch. dsh-base's
        # plugin-package-inventory-deepseek resolves every active plugin to an
        # owning package on each request, and charges a loose module to the
        # nearest package.json above it -- which here is the profile manifest
        # dsh scaffolds, declaring a name and no version, which that resolver
        # rejects by throwing. It arrives as REQUEST_EXTENSION on the first
        # request and every one after it, so the run dies before the agent's
        # first token. A manifest of its own ends the walk one directory
        # earlier, with a version the resolver accepts.
        cp "$REPO/script/dsh_stream.mjs" \
           "$AGENT_HOME/.dsh/profiles/headless/gsb-stream/index.mjs"
        cp "$REPO/script/dsh_stream_package.json" \
           "$AGENT_HOME/.dsh/profiles/headless/gsb-stream/package.json" ;;
    codex)
        HB="$(find_tool codex)"
        CODEX_DIR="$(dirname "$HB")"
        allow_path "$HB"; allow_path "$(readlink -f "$HB")"
        allow_path "$CODEX_DIR"
        allow_path "$(dirname "$CODEX_DIR")/lib/node_modules"
        HARNESS_PATH="$CODEX_DIR:"
        CRED_SRC=("$OWNER_HOME/.codex/auth.json" "$OWNER_HOME/.codex/config.toml")
        CRED_DST=("$AGENT_HOME/.codex/auth.json" "$AGENT_HOME/.codex/config.toml")
        # auth.json rotates the same way claude's does. config.toml is settings,
        # and is TOML besides -- the shape check below only reads JSON.
        WRITEBACK_SRC=("$AGENT_HOME/.codex/auth.json")
        WRITEBACK_DST=("$OWNER_HOME/.codex/auth.json")
        CRED_HINT="run 'codex' once and log in first" ;;
esac

if [ "${#CRED_SRC[@]}" -gt 0 ]; then
    for f in "${CRED_SRC[@]}"; do
        [ -r "$f" ] || { echo "sandbox: $f not readable; $CRED_HINT" >&2; exit 1; }
    done
    for i in "${!CRED_SRC[@]}"; do
        d="$(dirname "${CRED_DST[$i]}")"
        mkdir -p "$d"
        cp "${CRED_SRC[$i]}" "${CRED_DST[$i]}"
    done
fi
for i in "${!CRED_OPT_SRC[@]}"; do
    [ -r "${CRED_OPT_SRC[$i]}" ] || continue
    mkdir -p "$(dirname "${CRED_OPT_DST[$i]}")"
    cp "${CRED_OPT_SRC[$i]}" "${CRED_OPT_DST[$i]}"
done

# qwen's reasoning effort is a settings key, not a flag: it has no CLI switch
# and reads no environment variable for it. So it is written into the copy made
# just above, over whatever the invoking user had there. Nothing is being
# translated -- qwen's ladder is the same one claude names -- and the value
# arrives from eval_single_harness.py --effort as GSB_QWEN_EFFORT.
#
# A failure here ends the run instead of continuing: an effort that could not be
# pinned would be reported as though it had been.
if [ "$HARNESS" = qwen ] && [ -n "${GSB_QWEN_EFFORT:-}" ]; then
    if ! "$PY" -c '
import json, os, sys
path, effort = sys.argv[1], sys.argv[2]
try:
    with open(path) as f:
        settings = json.load(f)
except FileNotFoundError:
    settings = {}
if not isinstance(settings, dict):
    raise SystemExit(path + ": not a JSON object")
model = settings.get("model")
settings["model"] = model if isinstance(model, dict) else {}
settings["model"]["reasoningEffort"] = effort
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump(settings, f, indent=2)
' "$AGENT_HOME/.qwen/settings.json" "$GSB_QWEN_EFFORT"; then
        echo "sandbox: could not pin qwen's reasoning effort in" \
             "$AGENT_HOME/.qwen/settings.json" >&2
        exit 1
    fi
fi
# A private bin holding only what the agent is meant to run. The alternative --
# putting ~/.local/bin on its PATH -- would expose every other harness that
# happens to live there.
mkdir -p "$AGENT_HOME/bin" "$AGENT_HOME/tmp"
ln -sf "$(readlink -f "$HB")" "$AGENT_HOME/bin/$HARNESS_BIN"
ln -sf "$(readlink -f "$XMAKE")" "$AGENT_HOME/bin/xmake"
# A harness that is a script needs its interpreter on the same private PATH:
# `#!/usr/bin/env node` is resolved against the agent's PATH, not this one.
if [ -n "$NODE" ]; then
    ln -sf "$(readlink -f "$NODE")" "$AGENT_HOME/bin/node"
fi
chown -R "$AGENT_UID:$AGENT_GID" "$AGENT_HOME"
chmod 700 "$AGENT_HOME"

# --- what the agent must NOT be able to reach ----------------------------
chmod 700 "$REPO"          # the owner keeps full access; every other uid loses it

# Work dirs from earlier runs, identified by their owner rather than by name, so
# unrelated directories that happen to sit alongside are never touched.
for d in "$WORK_ROOT"/*; do
    [ -d "$d" ] && [ "$d" != "$WORK" ] || continue
    # An agent user, or -- after a run was killed and its user reaped -- a bare
    # numeric uid with no account left. Both are previous runs; reclaim them.
    case "$(stat -c %U "$d" 2>/dev/null || true)" in
        gsbagent*|[0-9]*) chown -R root:root "$d" 2>/dev/null || true
                          chmod -R go-rwx "$d" 2>/dev/null || true ;;
    esac
done
# Traversable but not listable, so the agent cannot enumerate other benchmarks.
# Only the work root this harness manages -- never a shared directory such as
# /tmp that a caller may have passed.
chmod o+x "$WORK_ROOT" 2>/dev/null || true
[ "$WORK_ROOT" = "${REPO}_wkdir" ] && chmod 711 "$WORK_ROOT"

if [ "$RO" = 1 ]; then
    chown -R root:root "$WORK"; chmod -R u=rwX,go=rX "$WORK"
else
    chown -R "$AGENT_UID:$AGENT_GID" "$WORK"; chmod -R u=rwX,go= "$WORK"
fi

# --- verify, and refuse to run if any of it is not true ------------------
fail=0
check() {  # <description> <ok|fail> <command...>
    local desc="$1" want="$2"; shift 2
    if as_agent "$@" >/dev/null 2>&1; then got=ok; else got=fail; fi
    [ "$got" = "$want" ] || { echo "sandbox: check failed: $desc" >&2; fail=1; }
}
check "repo is unreadable to the agent"      fail test -r "$REPO"
check "repo is untraversable by the agent"   fail test -x "$REPO"
check "reference is unreachable"             fail cat "$REPO/benchmark"
check "work dir is readable"                 ok   test -r "$WORK"
if [ "$RO" = 1 ]; then
    check "work dir is read-only"            fail touch "$WORK/.probe_ro"
else
    check "work dir is writable"             ok   touch "$WORK/.probe_rw"
    as_agent rm -f "$WORK/.probe_rw" || true
fi
[ "$fail" -eq 0 ] || { echo "sandbox: refusing to run unconfined" >&2; exit 1; }

# --- run -----------------------------------------------------------------
# env -i: the agent inherits nothing, so host credentials (a pod's injected API
# key, cloud tokens) never reach it. Proxy settings are passed through because
# without them the model API may be unreachable.
AGENT_PATH="$AGENT_HOME/bin:$PY_PREFIX/bin:$CUDA_BIN:/usr/bin:/bin"
proxy=()
for v in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
    [ -n "${!v:-}" ] && proxy+=("$v=${!v}")
done

# Two host secrets are forwarded, each only to the harness it belongs to. They
# are the two that read a key from the environment: gemini unless the invoking
# user logged in with OAuth, and dsh ahead of its own credential files -- and a
# key is not a file there is anything to copy. Every other harness logs in
# through a credential file of its own -- ~/.claude/.credentials.json,
# ~/.codex/auth.json, ~/.local/share/opencode/auth.json -- which is copied into
# the agent's home above rather than passed through the environment, so nothing
# else the host exported reaches the agent.
secret=()
if [ "$HARNESS" = gemini ] && [ -n "${GEMINI_API_KEY:-}" ]; then
    secret+=("GEMINI_API_KEY=$GEMINI_API_KEY")
fi
if [ "$HARNESS" = deepseek ] && [ -n "${DEEPSEEK_API_KEY:-}" ]; then
    secret+=("DEEPSEEK_API_KEY=$DEEPSEEK_API_KEY")
fi

# Not secrets, but harness-specific all the same: values eval_single_harness.py
# sets for one harness, which env -i would otherwise drop like everything else
# it was not told to keep. Each is forwarded only to the harness it belongs to,
# so no run inherits a setting meant for another.
#
#   deepseek  GSB_DSH_MODEL, GSB_DSH_EFFORT -- the model and the reasoning
#             effort the run is scored on. dsh's headless profile takes neither
#             as a flag, so each reaches it as a value script/dsh_patch.yml
#             reads when it composes the profile; unset leaves those rows on
#             the defaults the patch restates.
#   opencode  OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX -- the per-turn output
#             ceiling. opencode clamps every request to min(the model's own
#             output limit, a hardcoded 32000), and 32000 is less than one
#             high-effort turn of reasoning on the models it routes to: a
#             glm-5.3 run of this benchmark was cut off at exactly that,
#             mid-thought, having written nothing. Read under its own name
#             rather than a GSB_ one because the CLI is what reads it.
declare -A harness_env_names=(
    [deepseek]="GSB_DSH_MODEL GSB_DSH_EFFORT"
    [opencode]="OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"
)
harness_env=()
for v in ${harness_env_names[$HARNESS]:-}; do
    if [ -n "${!v:-}" ]; then
        harness_env+=("$v=${!v}")
    fi
done
# qwen's is not passed through to the agent at all: it was applied to the
# settings copy above, and forwarding it as well would suggest the CLI reads it.

cd "$WORK"      # the agent starts in its work dir, as it does under bwrap

# The three DSH_* values below are dsh's side of what the other harnesses take
# as flags. danger-full-access turns off dsh's own file-effect sandbox, which is
# the counterpart of claude's --dangerously-skip-permissions and codex's
# --dangerously-bypass-approvals-and-sandbox: this script is what confines the
# agent, and dsh's bwrap/Landlock backends are exactly what does not work on the
# hosts it exists for. DSH_TELEMETRY_MODE=DISABLED keeps a benchmark run from
# uploading its own session log -- it restates dsh's own default, so it is a
# guard against that default changing rather than a change of behaviour.
#
# QWEN_CODE_SUPPRESS_YOLO_WARNING is the same kind of thing for qwen, which
# otherwise prints a plain-text warning about running --yolo unsandboxed into
# the middle of its JSON stream. The warning is right about every run it can
# see; this one is confined by the script printing it, and the log it would
# corrupt is what the web audit reads.

set +e
setpriv --reuid "$AGENT_UID" --regid "$AGENT_GID" --clear-groups --inh-caps=-all -- \
    env -i \
        HOME="$AGENT_HOME" \
        PATH="$AGENT_PATH" \
        TMPDIR="$AGENT_HOME/tmp" \
        TERM="${TERM:-dumb}" \
        LANG="${LANG:-C.UTF-8}" \
        LC_ALL="${LC_ALL:-C.UTF-8}" \
        IS_SANDBOX=1 \
        CODEX_HOME="$AGENT_HOME/.codex" \
        DSH_HOME="$AGENT_HOME/.dsh" \
        DSH_PERMISSION_MODE=danger-full-access \
        DSH_TELEMETRY_MODE=DISABLED \
        QWEN_CODE_SUPPRESS_YOLO_WARNING=1 \
        XMAKE_PROGRAM_DIR="${XMAKE_PROGRAM_DIR:-$OWNER_HOME/.local/share/xmake}" \
        CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 \
        "${proxy[@]+"${proxy[@]}"}" \
        "${secret[@]+"${secret[@]}"}" \
        "${harness_env[@]+"${harness_env[@]}"}" \
        "$@"
rc=$?
set -e
exit $rc
