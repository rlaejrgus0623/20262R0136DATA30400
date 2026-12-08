#!/usr/bin/env python3
"""Regenerate autoresearch/session/dashboard.md from the worker's results (branch ar/results) and the
queue notes. Only the firewall-checked numbers are read."""
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def main():
    subprocess.run(["git", "fetch", "-q", "origin", "+refs/heads/ar/queue:refs/remotes/origin/ar/queue",
                    "+refs/heads/ar/results:refs/remotes/origin/ar/results"], cwd=REPO, capture_output=True)
    queued = sorted(Path(n).stem for n in git("ls-tree", "--name-only", "origin/ar/queue", "queue/").splitlines()
                    if n.endswith(".json"))
    done = {Path(n).stem for n in git("ls-tree", "--name-only", "origin/ar/results", "results/").splitlines()}
    rows, best = [], None
    for rid in queued:
        req = json.loads(git("show", f"origin/ar/queue:queue/{rid}.json") or "{}")
        res = json.loads(git("show", f"origin/ar/results:results/{rid}.json")) if rid in done else None
        m = res["metrics"] if res else {}
        if res and res["status"] == "ok" and m.get("valid") == 1 and (best is None or m["J"] > best[1]):
            best = (rid, m["J"])
        fmt = lambda k, sign="": (f"{m[k]:{sign}.4f}" if k in m else "")
        rows.append(f"| {rid} | {req.get('commit', '')[:8]} | {res['status'] if res else 'pending'} | {fmt('J')} | "
                    f"{fmt('r10_real')} | {fmt('r10_seen')} | {fmt('r10_unseen')} | {fmt('dJ', '+')} | "
                    f"{fmt('p_not_better')} | {(res['timing'].get('run_s', 0) / 60 if res else 0):.0f} | "
                    f"{req.get('note', '')[:90]} |")
    beat = git("show", "origin/ar/results:_status.json")
    state = json.loads(beat)["worker"].get("state") if beat else "no heartbeat"
    uptime = json.loads(beat)["timing"].get("uptime_h") if beat else 0
    lines = [
        "# Autoresearch dashboard", "",
        f"Updated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. Worker: {state}, uptime {uptime} h.",
        f"Best valid run (raw J, before keep/discard rules): {best[0]} J={best[1]:.4f}" if best else "No valid run yet.",
        "", "| run | commit | status | J | real | seen | unseen | dJ vs ref | p(not better) | min | hypothesis |",
        "|---|---|---|---|---|---|---|---|---|---|---|", *rows, "",
        "Decisions (keep/discard) and analysis: worklog.md. Metric definitions: ../program.md.",
    ]
    out = REPO / "autoresearch" / "session" / "dashboard.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
