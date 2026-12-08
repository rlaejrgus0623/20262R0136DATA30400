"""LOCKED metrics firewall: the only path from the data machine back to the agent (do not edit).

Course rule: review text, including summaries or rewritten versions, must not be sent to external LLM
services. The agent therefore never runs commands on the data machine. The worker returns one JSON
object per experiment, and this module guarantees its content can only be:
  - finite numbers under short identifier-like keys (metrics, timings, counts),
  - short version/identifier strings from a strict character set (library versions, GPU name, hashes),
  - for a crash: the exception class name and the (file, line, function) of frames inside the
    experiment's own source tree. Exception messages and log lines are never returned, because they
    can contain data values.
Anything else is dropped (and counted in `dropped`).
"""
import math
import re

KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:+-]{0,63}$")
TOKEN_RE = re.compile(r"^[A-Za-z0-9 ._+()/-]{0,64}$")
ID_RE = re.compile(r"^[0-9]{3,6}$")
SHA_RE = re.compile(r"^[0-9a-f]{7,64}$")
EXC_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]{0,80})(?::|$)")
FRAME_RE = re.compile(r'^\s*File "([^"]+)", line (\d+), in ([A-Za-z0-9_<>.]{1,60})\s*$')
PATH_RE = re.compile(r"^[A-Za-z0-9_./-]{1,120}$")
STATUSES = {"ok", "crash", "timeout", "invalid", "stopped"}
MAX_NUMBERS = 400


def numbers(obj, dropped, prefix=""):
    """Flatten a dict to {key: finite number}; everything else is dropped."""
    out = {}
    if not isinstance(obj, dict):
        dropped[0] += 1
        return out
    for key, value in obj.items():
        name = f"{prefix}{key}"
        if not isinstance(key, str) or not KEY_RE.match(name):
            dropped[0] += 1
        elif isinstance(value, dict):
            out.update(numbers(value, dropped, prefix=name + "."))
        elif isinstance(value, bool):
            out[name] = int(value)
        elif isinstance(value, (int, float)) and math.isfinite(value):
            out[name] = value
        else:
            dropped[0] += 1
        if len(out) >= MAX_NUMBERS:
            break
    return out


def tokens(obj, dropped):
    out = {}
    for key, value in (obj or {}).items():
        if isinstance(key, str) and KEY_RE.match(key) and isinstance(value, str) and TOKEN_RE.match(value):
            out[key] = value
        else:
            dropped[0] += 1
    return out


def traceback_summary(log_text, source_root):
    """Exception class + frames inside source_root from the last Python traceback in a log.
    Frame paths are returned relative to source_root; frames elsewhere (libraries) are counted only."""
    lines = log_text.splitlines()
    start = max((i for i, l in enumerate(lines) if l.startswith("Traceback (most recent call last)")), default=None)
    if start is None:
        return None
    frames, outside, exc = [], 0, None
    root = str(source_root).rstrip("/") + "/"
    for line in lines[start + 1:]:
        m = FRAME_RE.match(line)
        if m:
            path, lineno, func = m.groups()
            rel = path[len(root):] if path.startswith(root) else None
            if rel is not None and PATH_RE.match(rel) and ".." not in rel:
                frames.append({"file": rel, "line": int(lineno), "func": func})
            else:
                outside += 1
            continue
        if line and not line.startswith(" "):
            m = EXC_RE.match(line)
            if m:
                exc = m.group(1)
                break
    return {"exception": exc or "unknown", "frames": frames[-12:], "library_frames": outside}


def flags(log_text):
    """Fixed-phrase checks only (no text is returned)."""
    return {"oom": int("CUDA out of memory" in log_text or "OutOfMemoryError" in log_text),
            "killed": int("\nKilled" in log_text)}


def build_result(*, run_id, commit, status, metrics, aux, env, error, timing, worker):
    dropped = [0]
    if not ID_RE.match(str(run_id)) or not SHA_RE.match(str(commit)) or status not in STATUSES:
        raise ValueError("result identity fields are malformed")
    result = {
        "id": str(run_id), "commit": str(commit), "status": status,
        "metrics": numbers(metrics or {}, dropped),
        "aux": numbers(aux or {}, dropped),
        "timing": numbers(timing or {}, dropped),
        "env": tokens(env, dropped),
        "worker": tokens(worker, dropped),
    }
    if error:
        clean = {"exception": error.get("exception") if isinstance(error.get("exception"), str)
                 and EXC_RE.match(error.get("exception", "")) else "unknown",
                 "frames": [], "flags": numbers(error.get("flags", {}), dropped),
                 "library_frames": error.get("library_frames", 0) if isinstance(error.get("library_frames"), int) else 0,
                 "phase": error.get("phase") if error.get("phase") in ("experiment", "scorer", "setup") else "unknown"}
        for f in error.get("frames", [])[:12]:
            if (isinstance(f, dict) and isinstance(f.get("file"), str) and PATH_RE.match(f["file"])
                    and ".." not in f["file"] and isinstance(f.get("line"), int)
                    and isinstance(f.get("func"), str) and re.match(r"^[A-Za-z0-9_<>.]{1,60}$", f["func"])):
                clean["frames"].append({"file": f["file"], "line": f["line"], "func": f["func"]})
            else:
                dropped[0] += 1
        result["error"] = clean
    result["dropped"] = dropped[0]
    return result
