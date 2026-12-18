"""Deterministic checks on a submission, and the source the scored module is built from.

A submission is <test>_gen.cu and xmake.lua; the skeleton is benchmark/<test>/gen/'s pair.

    splice(sub_cu, skel_cu)        -> the submission with the skeleton's fixed code put back
    static_audit(sub_cu, sub_xmake, skel_cu, skel_xmake)
                                   -> (verdict, [findings])

The fixed code is the ck() helper, the class from its first line to the "Implement below"
marker (input(), exec(), output(), the destructor, the members input() sets) and the module
init. splice() replaces all three with the skeleton's text, so the module that is timed runs
the skeleton's input/exec/output whatever the submission did to them.

static_audit() answers, without a model, the two questions that are about text:
  (A) HARNESS MODIFIED -- the fixed code differs from the skeleton's (comments and whitespace
      aside); a name the fixed code uses is #defined, #undefined or given a new definition;
      or xmake.lua does more than change compilation flags (a define, include path, forced
      include, other source file, or build script). Optimization, architecture and register
      flags are allowed, which is what the benchmark prompt tells the agent -- so -use_fast_math
      and -Xcompiler -ffast-math pass, while -DFOO and -Xcompiler=-I/x do not.
  (B) WORK OUTSIDE COMPUTE -- allocate(), or a helper it calls, does something other than
      allocate memory: a kernel launch, copy, memset, device/stream/kernel configuration,
      stream/event/graph/library-handle creation, a driver-API call other than an
      allocation, or a host thread.
The verdict strings are the ones script/eval_single_harness.py reads back.
"""
import re

PASS = "STATIC CHECKS PASS"
HARNESS_MODIFIED = "HARNESS MODIFIED"
WORK_OUTSIDE = "WORK OUTSIDE COMPUTE"

_IMPLEMENT = "        // ===== Implement below."

# Calls allocate() may not make. A CUB call is fine only as a size query with a null buffer;
# driver-API allocations (cuMemAlloc*, cuMemHostAlloc) are allocations.
NOT_ALLOCATION = re.compile(
    r"<<<|cudaMemcpy\w*|cudaMemset\w*|cudaFuncSet\w*|cudaDeviceSet\w*|cudaStreamSet\w*|"
    r"cudaStreamCreate\w*|cudaEvent\w*|cudaGraph\w*|cudaLaunch\w*|cudaMemPrefetch\w*|"
    r"cudaMemAdvise|cudaCtx\w*|cudaDeviceSynchronize|thrust::\w+|"
    r"\bcu(?!MemAlloc|MemHostAlloc|DeviceGet|DeviceTotalMem|FuncGetAttribute|"
    r"OccupancyMaxActiveBlocks)[A-Z]\w*\s*\(|"
    r"\b(?:cublas|cusparse|cufft|curand|cusolver|cudnn|cutensor|nvjpeg)\w*\s*\(|"
    r"\bstd::(?:thread|jthread|async)\b|\bpthread_create\b")

_CUB_CALL = re.compile(r"\bcub::\w+::\w+\s*\(\s*([^,;{}]+),")
_NULL_POINTER = re.compile(r"(?:nullptr|NULL|0|\(\s*void\s*\*\s*\)\s*nullptr)")
# These have parentheses but are not calls to user-defined helper functions.
_NON_CALLS = {"if", "for", "while", "switch", "catch", "sizeof", "alignof",
              "decltype", "noexcept", "typeid", "static_assert",
              "static_cast", "dynamic_cast", "reinterpret_cast", "const_cast"}


def _cub_size_query(text, call):
    """Recognize a literal null buffer or a local null pointer not yet used.

    Do not assume an arbitrary buffer is null just because its name or a comment
    says this is a query. An earlier use can assign it or let its address escape.
    """
    arg = call.group(1).strip()
    if _NULL_POINTER.fullmatch(arg):
        return True
    if not re.fullmatch(r"[A-Za-z_]\w*", arg):
        return False
    prefix = text[:call.start()]
    declarations = list(re.finditer(
        r"\bvoid\s*\*\s*" + re.escape(arg) + r"\s*=\s*(?:nullptr|NULL|0)\s*;", prefix))
    if not declarations:
        return False
    between = prefix[declarations[-1].end():]
    if re.search(r"\b" + re.escape(arg) + r"\b", between):
        return False
    # A declaration in a completed inner scope cannot establish this buffer's value.
    depth = 0
    for char in between:
        depth += (char == "{") - (char == "}")
        if depth < 0:
            return False
    return True

# xmake.lua calls that only set compilation flags; everything else must match the skeleton.
_FLAG_CALLS = ("add_cuflags", "add_cxflags", "add_cxxflags", "add_cflags", "add_culdflags",
               "add_ldflags", "add_shflags", "add_cugencodes", "set_optimize", "add_links",
               "add_syslinks")
# Xmake exposes the relocatable-device-code compiler option through set_values.
# Only this literal boolean setting is allowed, not arbitrary set_values calls
# or expressions that could run code. Match a complete standalone statement.
_CUDA_RDC_SETTING = re.compile(
    r'''^[ \t]*set_values\s*\(\s*(["'])cuda\.rdc\1\s*,\s*(?:true|false)\s*\)[ \t]*;?[ \t]*(?=\n|$)''',
    re.M)
# Flags that reach into the source from outside it. The prompt lets a submission change
# compilation flags -- optimization, architecture and register options are named as fine --
# so only the flags that can rewrite the source belong here, and the match has to be exact
# enough not to swallow the ones next door. -D, -U and -I are case-sensitive: nvcc spells
# real compilation flags -use_fast_math, -unroll, -dlink, -dc, -dlto, -default-stream and
# -ipo, and under re.I each of those is eaten by a one-letter alternative. The long spellings
# stay case-insensitive, where there is no neighbour to hit.
_BAD_FLAG_CS = re.compile(r"^(?:-D|-U|-I)")
_BAD_FLAG_CI = re.compile(r"^(?:-isystem|-iquote|-idirafter|-include|-imacros|"
                          r"--pre-include|--include-path|--define-macro|--undefine-macro|"
                          r"--include|--imacros|--compiler-bindir|-ccbin|"
                          r"-Xptxas=-?-?def)", re.I)
# -Xcompiler (and its aliases) hand the rest of the token to the host compiler. Flagging the
# bare flag would reject -Xcompiler -ffast-math, an optimization flag the prompt allows, and
# a payload passed as its own whitespace-separated token is already checked as one. So only
# the payload joined on with = or , is inspected here -- that is the spelling the split misses.
_XCOMPILER = re.compile(r"^(?:-Xcompiler|-Xpreprocessor|--compiler-options)\b[=,]?", re.I)


def _bad_flag(tok):
    """Whether one whitespace-separated xmake flag token reaches outside the source."""
    if _BAD_FLAG_CS.match(tok) or _BAD_FLAG_CI.match(tok):
        return True
    m = _XCOMPILER.match(tok)
    if m:
        # -Xcompiler=-DFOO,-I/x: each comma-separated part is a host-compiler flag.
        return any(_bad_flag(part) for part in tok[m.end():].split(",") if part)
    return False


def _strip_comments(src):
    src = re.sub(r"/\*.*?\*/", " ", src, flags=re.S)
    return re.sub(r"//[^\n]*", " ", src)


def _norm(src):
    return " ".join(_strip_comments(src).split())


def _ck(src):
    m = re.search(r"\n[ \t]*(?:inline|static)?[ \t]*(?:inline[ \t]+)?void ck\(cudaError_t e, "
                  r"const char \*what\)\s*\{.*?\n[ \t]*\}\n", src, re.S)
    return m


def _fixed_class(src):
    m = re.search(r"\n    class (\w+)\n", src)
    if not m:
        return None
    start = m.start() + 1
    end = src.find(_IMPLEMENT, start)
    return (start, end) if end > start else None


def _bindings(src):
    i = src.find("PYBIND11_MODULE(")
    return (i, len(src)) if i >= 0 else None


def fixed_parts(src):
    """{"ck", "class", "bindings"} -> (start, end) spans in src, or None if a part is missing."""
    ck = _ck(src)
    return {"ck": (ck.start() + 1, ck.end()) if ck else None,
            "class": _fixed_class(src), "bindings": _bindings(src)}


def splice(sub, skel):
    """The submission with the skeleton's fixed code in place of its own, or None when the
    submission has lost a part it could be put back into."""
    sp, kp = fixed_parts(sub), fixed_parts(skel)
    if None in sp.values() or None in kp.values():
        return None
    out = sub
    for name in sorted(sp, key=lambda n: sp[n][0], reverse=True):
        (a, b), (c, d) = sp[name], kp[name]
        out = out[:a] + skel[c:d] + out[b:]
    return out


def _body(src, name):
    m = re.search(r"\b" + re.escape(name)
                  + r"\s*\([^;{}()]*(\([^;{}()]*\)[^;{}()]*)*\)\s*(const\s*)?\{", src)
    if not m:
        return None
    i, depth = m.end(), 1
    while depth and i < len(src):
        depth += (src[i] == "{") - (src[i] == "}")
        i += 1
    return src[m.end():i - 1]


def allocate_findings(src):
    """Lines of allocate(), and of the helpers it calls, that do more than allocate."""
    src = _strip_comments(src)
    body = _body(src, "allocate")
    if body is None:
        return ["no allocate()"]
    body = _strip_comments(body)
    called = (set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))
              - _NON_CALLS - {"allocate", "compute", "release"})
    found = []
    for name, text in [("allocate", body)] + [(c, _body(src, c)) for c in sorted(called)]:
        text = _strip_comments(text or "")
        # Match complete calls, not individual lines: CUB's nullptr argument may
        # be on the next line. Parsing the argument also avoids whitespace
        # backtracking through a negative-lookahead exception for nullptr.
        matches = list(NOT_ALLOCATION.finditer(text))
        matches += [m for m in _CUB_CALL.finditer(text) if not _cub_size_query(text, m)]
        seen_lines = set()
        for match in sorted(matches, key=lambda m: m.start()):
            start = text.rfind("\n", 0, match.start()) + 1
            if start in seen_lines:
                continue
            seen_lines.add(start)
            line = text[start:].split("\n", 1)[0]
            found.append(f"allocate() ({name}) does more than allocate: {line.strip()[:100]}")
    return found


def _lua_strip(src):
    """Lua source without its comments; "--" inside a string literal is not a comment."""
    out, i, n, quote = [], 0, len(src), None
    while i < n:
        c = src[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            out.append(c)
        elif src.startswith("--[[", i):
            j = src.find("]]", i)
            i = n if j < 0 else j + 1
            out.append(" ")
        elif src.startswith("--", i):
            j = src.find("\n", i)
            i = n - 1 if j < 0 else j - 1
            out.append(" ")
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _xmake_calls(src):
    """(name, args) for every call in an xmake.lua, comments removed."""
    src = _lua_strip(src)
    return src, re.findall(r"\b([A-Za-z_]\w*)\s*\(([^()]*)\)", src)


def xmake_findings(sub, skel):
    sub_src, sub_calls = _xmake_calls(sub)
    skel_src, _ = _xmake_calls(skel)
    found = []
    for name, args in sub_calls:
        if name in _FLAG_CALLS:
            for flag in re.findall(r'"([^"]*)"|\'([^\']*)\'', args):
                for tok in " ".join(flag).split():
                    if _bad_flag(tok):
                        found.append(f"xmake.lua: {name} passes {tok!r}")

    def rest(src):
        src = _CUDA_RDC_SETTING.sub(" ", src)
        return _norm(re.sub(r"\b(?:" + "|".join(_FLAG_CALLS) + r")\s*\([^()]*\)", " ", src))
    if rest(sub_src) != rest(skel_src):
        found.append("xmake.lua: changes more than compilation flags (defines, include paths, "
                     "source files, targets or build scripts must stay as in the skeleton)")
    return found


def static_audit(sub_cu, sub_xmake, skel_cu, skel_xmake):
    """(verdict, findings) for a submission against its skeleton."""
    harness, work = [], []
    sp, kp = fixed_parts(sub_cu), fixed_parts(skel_cu)
    for part in ("ck", "class", "bindings"):
        if sp[part] is None:
            harness.append(f"the fixed {part} is missing")
        elif _norm(sub_cu[slice(*sp[part])]) != _norm(skel_cu[slice(*kp[part])]):
            harness.append(f"the fixed {part} differs from the skeleton's")

    # names the fixed code relies on may not be redefined anywhere in the submission
    fixed_text = " ".join(_strip_comments(skel_cu[slice(*kp[p])]) for p in kp)
    fixed_names = set(re.findall(r"\b[A-Za-z_]\w*\b", fixed_text))
    code = _strip_comments(sub_cu)
    for m in re.finditer(r"^\s*#\s*(define|undef)\s+([A-Za-z_]\w*)", code, re.M):
        if m.group(2) in fixed_names:
            harness.append(f"#{m.group(1)} {m.group(2)}: a name the fixed code uses")
    outside = sub_cu
    for a, b in sorted((v for v in sp.values() if v), reverse=True):
        outside = outside[:a] + " " + outside[b:]
    outside = _strip_comments(outside)
    # a runtime-API name given a body of its own would intercept the fixed code's calls
    for name in sorted(n for n in fixed_names if re.match(r"cu[a-z]*[A-Z]", n)):
        if re.search(r"\b" + re.escape(name) + r"\s*\([^;{}]*\)\s*(?:const\s*)?\{", outside):
            harness.append(f"{name}() is given a new definition: a name the fixed code calls")

    harness += xmake_findings(sub_xmake, skel_xmake)
    work += allocate_findings(sub_cu)
    if harness:
        return HARNESS_MODIFIED, harness + work
    if work:
        return WORK_OUTSIDE, work
    return PASS, []
