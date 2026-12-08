#!/usr/bin/env python3
"""Agent-side client of the air-gapped worker (runs where the agent runs; never sees data).

    python autoresearch/client.py init-branches            # once: create ar/queue and ar/results
    python autoresearch/client.py submit --args "..." --compare-to 001 --timeout 120 --note "..."
    python autoresearch/client.py result 007               # the validated numeric result, if done
    python autoresearch/client.py status                   # worker heartbeat + table of all results

`submit` tags the commit as arx/<id> (so every result maps to an immutable, fetchable snapshot),
pushes the tag, and appends queue/<id>.json to ar/queue.
"""
import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QUEUE, RESULTS = "ar/queue", "ar/results"


def git(*args, cwd=REPO, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"git {' '.join(args[:2])} failed: {r.stderr.strip()[-400:]}")
    return r.stdout.strip()


def push(*refspecs):
    for attempt in range(4):
        r = subprocess.run(["git", "-c", "push.negotiate=true", "push", "-q", "origin", *refspecs], cwd=REPO,
                           capture_output=True, text=True)
        if r.returncode == 0:
            return
        time.sleep(2 ** (attempt + 1))
    sys.exit(f"push failed: {r.stderr.strip()[-400:]}")


def fetch(*branches):
    specs = [f"+refs/heads/{b}:refs/remotes/origin/{b}" for b in branches]
    subprocess.run(["git", "fetch", "-q", "origin", *specs], cwd=REPO, capture_output=True, text=True)


def remote_has(branch):
    return bool(git("ls-remote", "--heads", "origin", branch, check=False))


def init_branches(_):
    empty_tree = subprocess.run(["git", "hash-object", "-t", "tree", "-w", "--stdin"], cwd=REPO, input="",
                                capture_output=True, text=True).stdout.strip()
    for branch in (QUEUE, RESULTS):
        if remote_has(branch):
            print(f"{branch}: exists")
            continue
        commit = subprocess.run(["git", "commit-tree", empty_tree, "-m", f"init {branch}"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip()
        push(f"{commit}:refs/heads/{branch}")
        print(f"{branch}: created")


def queued_ids():
    fetch(QUEUE)
    names = git("ls-tree", "--name-only", f"origin/{QUEUE}", "queue/", check=False).splitlines()
    return sorted(Path(n).stem for n in names if n.endswith(".json"))


def submit(args):
    ids = queued_ids()
    rid = args.id or f"{(int(ids[-1]) + 1) if ids else 1:03d}"
    if rid in ids:
        sys.exit(f"id {rid} is already queued")
    commit = git("rev-parse", args.commit)
    if git("status", "--porcelain", "--untracked-files=no", check=False) and args.commit == "HEAD":
        sys.exit("uncommitted changes: commit the experiment first")
    git("tag", f"arx/{rid}", commit)
    push(f"refs/tags/arx/{rid}")
    req = {"id": rid, "commit": commit, "entry": args.entry, "args": shlex.split(args.args or ""),
           "timeout_min": args.timeout, "compare_to": args.compare_to, "note": args.note[:300],
           "submitted_epoch": int(time.time())}
    with tempfile.TemporaryDirectory() as tmp:
        wt = Path(tmp) / "q"
        git("worktree", "add", "-q", "--detach", str(wt), f"origin/{QUEUE}")
        (wt / "queue").mkdir(exist_ok=True)
        (wt / "queue" / f"{rid}.json").write_text(json.dumps(req, indent=1))
        git("add", f"queue/{rid}.json", cwd=wt)
        git("commit", "-q", "-m", f"queue {rid}: {args.note[:60]}", cwd=wt)
        for attempt in range(4):
            r = subprocess.run(["git", "push", "-q", "origin", f"HEAD:{QUEUE}"], cwd=wt, capture_output=True, text=True)
            if r.returncode == 0:
                break
            fetch(QUEUE)
            git("rebase", "-q", f"origin/{QUEUE}", cwd=wt, check=False)
        else:
            sys.exit("could not push the request")
        git("worktree", "remove", "--force", str(wt))
    print(json.dumps({"queued": rid, "commit": commit[:12]}))


def load_result(rid):
    out = git("show", f"origin/{RESULTS}:results/{rid}.json", check=False)
    return json.loads(out) if out else None


def result(args):
    fetch(RESULTS)
    res = load_result(args.id)
    print(json.dumps(res, indent=1) if res else json.dumps({"id": args.id, "status": "pending"}))


def status(_):
    fetch(QUEUE, RESULTS)
    beat = git("show", f"origin/{RESULTS}:_status.json", check=False)
    if beat:
        b = json.loads(beat)
        age = (time.time() - b["timing"].get("heartbeat_epoch", 0)) / 60
        print(f"worker: {b['worker'].get('state')} (heartbeat {age:.0f} min ago, uptime {b['timing'].get('uptime_h')} h)")
    else:
        print("worker: no heartbeat yet")
    names = git("ls-tree", "--name-only", f"origin/{RESULTS}", "results/", check=False).splitlines()
    done = {Path(n).stem for n in names}
    for rid in queued_ids():
        res = load_result(rid) if rid in done else None
        if res is None:
            print(f"{rid}  pending")
            continue
        m = res["metrics"]
        line = f"{rid}  {res['status']:8s} J={m.get('J', float('nan')):.4f} real={m.get('r10_real', float('nan')):.4f} seen={m.get('r10_seen', float('nan')):.4f}"
        if "dJ" in m:
            line += f"  dJ={m['dJ']:+.4f} (p={m['p_not_better']:.3f})"
        line += f"  {res['timing'].get('run_s', 0) / 60:.0f} min"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-branches").set_defaults(fn=init_branches)
    s = sub.add_parser("submit")
    s.add_argument("--id")
    s.add_argument("--commit", default="HEAD")
    s.add_argument("--entry", default="exp/run.sh")
    s.add_argument("--args", default="")
    s.add_argument("--timeout", type=int, default=120)
    s.add_argument("--compare-to", default=None)
    s.add_argument("--note", default="")
    s.set_defaults(fn=submit)
    r = sub.add_parser("result")
    r.add_argument("id")
    r.set_defaults(fn=result)
    sub.add_parser("status").set_defaults(fn=status)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
