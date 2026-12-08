#!/usr/bin/env python3
"""LOCKED air-gapped experiment worker for the data machine (SageMaker). Do not edit during research.

The agent never gets a shell on this machine. It pushes an experiment commit (branch ar/exp/<id>) and a
request file queue/<id>.json to branch ar/queue. For each request this worker
  1. checks out the commit into its own worktree (code only),
  2. runs the entry script with a timeout; data/artifact/cache paths come in AR_* variables,
  3. scores the predictions with ITS OWN pinned copy of autoresearch/evaluate.py (and bench.py),
  4. pushes results/<id>.json to branch ar/results, built by firewall.build_result: numbers, version
     strings and crash locations only. Logs, predictions and submission files stay under --root.

Start it from a clean checkout of a reviewed commit (see autoresearch/README.md):
  python autoresearch/worker.py --project /home/ec2-user/SageMaker/<folder> --root /home/ec2-user/SageMaker/ar
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "autoresearch"))
import firewall  # noqa: E402

LOCKED = ("autoresearch/worker.py", "autoresearch/evaluate.py", "autoresearch/bench.py", "autoresearch/firewall.py")
QUEUE, RESULTS = "ar/queue", "ar/results"
ARG_RE = re.compile(r"^[A-Za-z0-9_.,=:+/-]{1,200}$")
ENTRY_RE = re.compile(r"^[A-Za-z0-9_./-]{1,100}$")
VERSION = "1"


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def git(*args, cwd=REPO, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed ({r.returncode}): {r.stderr.strip()[-300:]}")
    return r.stdout.strip()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Worker:
    def __init__(self, args):
        self.args = args
        self.root = args.root.resolve()
        self.project = args.project.resolve()
        self.data = self.project / "data"
        self.python = args.python
        for d in ("work", "runs", "cache", "store"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.results_wt = self.root / "results-wt"
        self.started = time.time()
        self.last_beat = 0.0

    # ------------------------------------------------------------------ setup
    def check_self(self):
        if git("status", "--porcelain", "--", *LOCKED):
            sys.exit("Locked harness files differ from the checked-out commit; refusing to start.")
        self.head = git("rev-parse", "HEAD")
        self.locked_hashes = {Path(f).stem: sha256(REPO / f)[:16] for f in LOCKED}
        for f in ("train_gold.json", "test_queries.json", "catalog.json"):
            if not (self.data / f).exists():
                sys.exit(f"missing {self.data / f}")
        probe = ("import json,sys,numpy,sklearn,torch,transformers\n"
                 "v={'python':sys.version.split()[0],'numpy':numpy.__version__,'sklearn':sklearn.__version__,"
                 "'torch':torch.__version__,'transformers':transformers.__version__,"
                 "'cuda':str(torch.cuda.is_available()),"
                 "'gpu':torch.cuda.get_device_name(0)[:60] if torch.cuda.is_available() else 'none'}\n"
                 "try:\n import lightgbm; v['lightgbm']=lightgbm.__version__\nexcept ImportError: v['lightgbm']='none'\n"
                 "print(json.dumps(v))")
        r = subprocess.run([self.python, "-c", probe], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit("The experiment python cannot import numpy/sklearn/torch/transformers; install requirements first.")
        self.env_info = json.loads(r.stdout.strip().splitlines()[-1])
        log(f"worker {VERSION} at {self.head[:10]}; env {self.env_info}")
        self.load_reference()

    def load_reference(self):
        test = json.loads((self.data / "test_queries.json").read_text(encoding="utf-8"))
        self.test_ids = [r["query_id"] for r in test]
        self.catalog_ids = {r["item_id"] for r in json.loads((self.data / "catalog.json").read_text(encoding="utf-8"))}
        self.train_items = {r["item_id"] for r in json.loads((self.data / "train_gold.json").read_text(encoding="utf-8"))}

    def setup_branches(self):
        git("fetch", "-q", "origin", f"+refs/heads/{QUEUE}:refs/remotes/origin/{QUEUE}",
            f"+refs/heads/{RESULTS}:refs/remotes/origin/{RESULTS}")
        if self.results_wt.exists():
            git("worktree", "remove", "--force", str(self.results_wt), check=False)
            shutil.rmtree(self.results_wt, ignore_errors=True)
        git("worktree", "prune")
        git("worktree", "add", "-q", "-B", RESULTS, str(self.results_wt), f"origin/{RESULTS}")

    # ------------------------------------------------------------------ queue
    def pending(self):
        git("fetch", "-q", "origin", f"+refs/heads/{QUEUE}:refs/remotes/origin/{QUEUE}")
        names = git("ls-tree", "--name-only", f"origin/{QUEUE}", "queue/").splitlines()
        queued = sorted(Path(n).stem for n in names if n.endswith(".json") and firewall.ID_RE.match(Path(n).stem))
        done = {p.stem for p in (self.results_wt / "results").glob("*.json")} if (self.results_wt / "results").exists() else set()
        return [q for q in queued if q not in done]

    def read_request(self, rid):
        req = json.loads(git("show", f"origin/{QUEUE}:queue/{rid}.json"))
        if req.get("op") == "stop":
            return req
        problems = []
        if req.get("id") != rid:
            problems.append(1)
        if not isinstance(req.get("commit"), str) or not re.match(r"^[0-9a-f]{40}$", req["commit"]):
            problems.append(2)
        entry = req.get("entry", "exp/run.sh")
        if not isinstance(entry, str) or not ENTRY_RE.match(entry) or ".." in entry:
            problems.append(3)
        args = req.get("args", [])
        if not isinstance(args, list) or len(args) > 40 or not all(isinstance(a, str) and ARG_RE.match(a) for a in args):
            problems.append(4)
        t = req.get("timeout_min", 120)
        if not isinstance(t, int) or not 1 <= t <= 720:
            problems.append(5)
        cmp = req.get("compare_to")
        if cmp is not None and not (isinstance(cmp, str) and firewall.ID_RE.match(cmp)):
            problems.append(6)
        req.update(entry=entry, args=args, timeout_min=t)
        return {"invalid": problems} if problems else req

    # ------------------------------------------------------------------ results
    def push_result(self, rid, result):
        path = self.results_wt / "results" / f"{rid}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(result, indent=1, sort_keys=True, allow_nan=False))
        self.commit_push([str(path.relative_to(self.results_wt))], f"result {rid}: {result['status']}")

    def beat(self, state, force=False):
        if not force and time.time() - self.last_beat < self.args.heartbeat_min * 60:
            return
        self.last_beat = time.time()
        status = firewall.build_result(
            run_id="000", commit=self.head, status="ok", metrics={}, aux={}, env=self.env_info, error=None,
            timing={"uptime_h": round((time.time() - self.started) / 3600, 3),
                    "heartbeat_epoch": int(time.time())},
            worker={"version": VERSION, "state": state, **self.locked_hashes})
        (self.results_wt / "_status.json").write_text(json.dumps(status, indent=1, sort_keys=True))
        self.commit_push(["_status.json"], f"worker status: {state}")

    def commit_push(self, paths, message):
        git("add", "--", *paths, cwd=self.results_wt)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=self.results_wt).returncode == 0:
            return  # nothing changed
        git("commit", "-q", "-m", message, cwd=self.results_wt)
        for attempt in range(5):
            r = subprocess.run(["git", "push", "-q", "origin", f"HEAD:{RESULTS}"], cwd=self.results_wt,
                               capture_output=True, text=True)
            if r.returncode == 0:
                return
            time.sleep(5 * (attempt + 1))
            git("fetch", "-q", "origin", f"+refs/heads/{RESULTS}:refs/remotes/origin/{RESULTS}", cwd=self.results_wt)
            git("rebase", "-q", f"origin/{RESULTS}", cwd=self.results_wt, check=False)
        log("WARNING: could not push results; they are kept locally and retried with the next push")

    # ------------------------------------------------------------------ run
    def check_test_csv(self, path):
        try:
            with open(path, newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            header, body = rows[0], rows[1:]
            ids = [r[0] for r in body if r]
            ok = (header == ["query_id"] + [f"item_id_{i}" for i in range(1, 11)] and len(body) == len(self.test_ids)
                  and sorted(ids) == sorted(self.test_ids)
                  and all(len(r) == 11 and len(set(r[1:])) == 10 and set(r[1:]) <= self.catalog_ids for r in body))
            share = sum(r[1] in self.train_items for r in body) / max(len(body), 1)
            return {"test_valid": int(ok), "test_rows": len(body), "test_top1_train_share": round(share, 4)}
        except (OSError, IndexError, csv.Error):
            return {"test_valid": 0}

    def gpu_sampler(self, stop, peak):
        while not stop.is_set():
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True)
            except OSError:
                return  # no nvidia-smi on this machine
            if r.returncode == 0:
                try:
                    peak[0] = max(peak[0], max(int(x) for x in r.stdout.split()))
                except ValueError:
                    pass
            stop.wait(10)

    def run(self, rid, req):
        commit = req["commit"]
        work, out = self.root / "work" / rid, self.root / "runs" / rid
        if out.exists():
            out.rename(out.with_name(f"{rid}.old{int(time.time())}"))
        out.mkdir(parents=True)
        git("fetch", "-q", "origin", f"+refs/heads/ar/exp/{rid}:refs/remotes/origin/ar/exp/{rid}", check=False)
        if git("cat-file", "-t", commit, check=False) != "commit":
            git("fetch", "-q", "origin", commit, check=False)
        if work.exists():
            git("worktree", "remove", "--force", str(work), check=False)
            shutil.rmtree(work, ignore_errors=True)
        git("worktree", "add", "-q", "--detach", str(work), commit)
        env = dict(os.environ, AR_ID=rid, AR_OUT=str(out), AR_CACHE=str(self.root / "cache"),
                   AR_PROJECT=str(self.project), AR_DATA=str(self.data), PYTHONHASHSEED="0",
                   PATH=str(Path(self.python).parent) + os.pathsep + os.environ.get("PATH", ""))
        if self.args.sid:
            env["AR_SID"] = self.args.sid
        stop, peak = threading.Event(), [0]
        sampler = threading.Thread(target=self.gpu_sampler, args=(stop, peak), daemon=True)
        sampler.start()
        began, status = time.time(), "ok"
        with open(out / "run.log", "w") as fh:
            proc = subprocess.Popen(["bash", req["entry"], *req["args"]], cwd=work, env=env, stdout=fh,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = proc.wait(timeout=req["timeout_min"] * 60)
            except subprocess.TimeoutExpired:
                status, rc = "timeout", -1
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
        stop.set()
        sampler.join(timeout=15)
        ran = time.time() - began
        metrics, error = {}, None
        if status == "ok" and rc != 0:
            status = "crash"
        if status == "ok":
            if (out / "preds").is_dir():
                cmd = [self.python, str(REPO / "autoresearch" / "evaluate.py"), "--data", str(self.data),
                       "--preds", str(out / "preds"), "--store", str(self.root / "store"), "--id", rid,
                       "--out", str(out / "metrics.json")]
                if req.get("compare_to"):
                    cmd += ["--compare-to", req["compare_to"]]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0 and (out / "metrics.json").exists():
                    metrics = json.loads((out / "metrics.json").read_text())
                    if metrics.get("valid") != 1:
                        status = "invalid"
                else:
                    status, error = "invalid", {"exception": "ScorerFailed", "phase": "scorer"}
            else:
                status, metrics = "invalid", {"no_predictions": 1}
        if status in ("crash", "timeout"):
            text = (out / "run.log").read_text(errors="replace")
            summary = firewall.traceback_summary(text, work) or {"exception": "unknown", "frames": []}
            error = {**summary, "flags": firewall.flags(text), "phase": "experiment"}
        aux = {}
        if (out / "aux.json").exists():
            try:
                aux = json.loads((out / "aux.json").read_text())
            except ValueError:
                aux = {"aux_unreadable": 1}
        if (out / "test_final.csv").exists():
            aux = {**aux, **self.check_test_csv(out / "test_final.csv")}
        result = firewall.build_result(
            run_id=rid, commit=commit, status=status, metrics=metrics, aux=aux, env=self.env_info, error=error,
            timing={"run_s": round(ran, 1), "gpu_peak_mb": peak[0], "exit_code": rc,
                    "finished_epoch": int(time.time())},
            worker={"version": VERSION, "head": self.head[:12], **self.locked_hashes})
        git("worktree", "remove", "--force", str(work), check=False)
        return result

    # ------------------------------------------------------------------ loop
    def loop(self):
        self.check_self()
        self.setup_branches()
        self.beat("idle", force=True)
        while True:
            if self.args.stop_after_hours and time.time() - self.started > self.args.stop_after_hours * 3600:
                self.beat("stopped: time budget reached", force=True)
                log("time budget reached; stopping")
                return
            try:
                todo = self.pending()
            except RuntimeError as e:
                log(f"fetch failed: {e}; retrying")
                time.sleep(self.args.poll)
                continue
            if not todo:
                self.beat("idle")
                time.sleep(self.args.poll)
                continue
            rid = todo[0]
            try:
                req = self.read_request(rid)
            except (RuntimeError, ValueError):
                req = {"invalid": [9]}
            if req.get("op") == "stop":
                self.push_result(rid, firewall.build_result(
                    run_id=rid, commit=self.head, status="stopped", metrics={}, aux={}, env=self.env_info,
                    error=None, timing={}, worker={"version": VERSION}))
                self.beat("stopped by request", force=True)
                log("stop request; exiting")
                return
            if "invalid" in req:
                result = firewall.build_result(
                    run_id=rid, commit=self.head, status="invalid",
                    metrics={f"request_error_{c}": 1 for c in req["invalid"]}, aux={}, env=self.env_info,
                    error=None, timing={}, worker={"version": VERSION})
            else:
                log(f"run {rid} ({req['entry']} {' '.join(req['args'])}, timeout {req['timeout_min']} min)")
                self.beat(f"running {rid}", force=True)
                try:
                    result = self.run(rid, req)
                except Exception as e:  # setup failure: report only its class
                    log(f"setup failure for {rid}: {e}")
                    result = firewall.build_result(
                        run_id=rid, commit=req["commit"], status="crash", metrics={}, aux={}, env=self.env_info,
                        error={"exception": type(e).__name__, "phase": "setup"}, timing={},
                        worker={"version": VERSION})
            log(f"result {rid}: {result['status']} {result['metrics'].get('J', '')}")
            self.push_result(rid, result)
            self.beat("idle", force=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True, help="folder with data/ and outputs_* (read-only)")
    ap.add_argument("--root", type=Path, required=True, help="worker folder: runs, caches, worktrees")
    ap.add_argument("--python", default=sys.executable, help="python with torch/transformers for experiments")
    ap.add_argument("--sid", default=None, help="student ID for the submission file name (stays on this machine)")
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--heartbeat-min", type=int, default=30)
    ap.add_argument("--stop-after-hours", type=float, default=None, help="stop taking runs after this wall time")
    Worker(ap.parse_args()).loop()


if __name__ == "__main__":
    main()
