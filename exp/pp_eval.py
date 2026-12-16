"""Cross-query post-processing study on the incumbent's saved final-stage scores (no GPU, no retraining).

Input: <runs>/<src>/out/final_scores.npz from a run with --dump-final-scores (012 configuration):
every candidate's raw GBDT score for test (final model, tune model, mean of the 5 CV fold models) and
for the validation parts (tune: out-of-fold, holdout: tune model).

Methods (ranking.postprocess):
  A  "dsm":  S = log softmax_i(z/tau) + alpha * log softmax_q(z/tau)
  B  "comp": S = z - lambda * max_{r != q} softmax_i(z_r/tau)
Competition sets: one validation part (real, seen or unseen proxy; never two parts of the same products
together) plus 0 .. 20,000 test queries (fixed-seed subsets). Validation rows compete with test rows
scored by the matching validation model (tune: fold mean, holdout: tune model). Only validation rows
are scored.

Selection on tune with the full test set (deployment condition): best J = 0.54 real + 0.46 seen per
method, with seen not more than 0.5 pt below the baseline; holdout is read only for the two selected
configurations and the baseline. The better of the two on tune J is written as this run's predictions
(holdout with the full test set as competition) and test_final.csv; baseline if neither beats it.
Numbers only go to aux.json (firewall limit 400).
"""
import csv
import filecmp
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ranking import gold_ranks, paired, postprocess, top_items  # noqa: E402

SRC = sys.argv[1] if len(sys.argv) > 1 else "045"
BASE = "012"
out_dir = Path(os.environ["AR_OUT"])
runs = out_dir.parent
d = np.load(runs / SRC / "out" / "final_scores.npz")
n_products = int(d["n_products"])
item_ids, test_qids = d["item_ids"], d["test_qids"]
T_items = d["test_items"]
T = {"final": d["test_final"], "tune": d["test_folds"], "holdout": d["test_tune"]}
KINDS, SPLITS = ("real", "seen", "unseen"), ("tune", "holdout")
val = {(k, s): (d[f"val_{k}_{s}_items"], d[f"val_{k}_{s}_gold"], d[f"val_{k}_{s}_scores"])
       for k in KINDS for s in SPLITS}
known_fit = np.zeros(n_products, bool)
known_fit[d["gold_fit"]] = True
known_all = np.zeros(n_products, bool)
known_all[d["gold_all"]] = True
perm = np.random.default_rng(42).permutation(len(T_items))
SIZES = (0, 2000, 5000, 10000, 15000, len(T_items))
FULL = len(T_items)
TAUS = (0.5, 1.0, 2.0)
GRID = {"dsm": (0.05, 0.1, 0.2, 0.4), "comp": (0.25, 0.5, 1.0, 2.0)}
aux = {}


def known_for(kind, split):
    if kind != "seen":
        return known_fit
    k = known_fit.copy()
    k[val[(kind, split)][1]] = True
    return k


def pad(a, width, fill):
    if a.shape[1] == width:
        return a
    out = np.full((len(a), width), fill, dtype=a.dtype)
    out[:, :a.shape[1]] = a
    return out


def context(kind, split, n):
    vi, vg, vs = val[(kind, split)]
    if n == 0:
        return vi, vs, len(vi)
    rows = perm[:n]
    w = max(vi.shape[1], T_items.shape[1])
    items = np.concatenate([pad(vi, w, -1), pad(T_items[rows], w, -1)])
    scores = np.concatenate([pad(vs, w, -np.inf), pad(T[split][rows], w, -np.inf)])
    return items, scores, len(vi)


def evaluate(kind, split, n, method, tau, weight, want_pen=False):
    items, scores, nv = context(kind, split, n)
    S = postprocess(items, scores, n_products, method, tau, weight)
    gold = val[(kind, split)][1]
    top = top_items(items[:nv], S[:nv])
    ranks = gold_ranks(items[:nv], S[:nv], gold)
    res = {"top": top, "ranks": ranks, "hits": ranks <= 10}
    if want_pen:
        S0 = postprocess(items, scores, n_products, method, tau, 0.0)
        valid = (items[:nv] >= 0) & np.isfinite(S[:nv])
        flat = items[(items >= 0) & np.isfinite(scores)]
        freq = np.bincount(flat, minlength=n_products)
        with np.errstate(invalid="ignore"):
            res["pen"] = (S0[:nv] - S[:nv])[valid]
        res["freq"] = freq[items[:nv][valid]]
    return res


base = {(k, s): evaluate(k, s, 0, "none", 1.0, 0.0) for k in KINDS for s in SPLITS}
for k in KINDS:
    for s in SPLITS:
        aux[f"base.{s}.{k}"] = float(base[(k, s)]["hits"].mean())


def changed(a, b):
    """Share of queries whose top-10 SET changed (order changes alone do not count)."""
    return float((np.sort(a, axis=1) != np.sort(b, axis=1)).any(axis=1).mean())


def J(r):
    return 0.54 * r["real"] + 0.46 * r["seen"]


def Jp(r):
    return 0.54 * r["unseen"] + 0.46 * r["seen"]


# ---- identity checks
csv_src, csv_base = runs / SRC / "test_final.csv", runs / BASE / "test_final.csv"
aux["check.src_csv_same_as_012"] = int(csv_src.exists() and csv_base.exists()
                                       and filecmp.cmp(csv_src, csv_base, shallow=False))
raw_top = top_items(T_items, T["final"])
with open(csv_src, newline="", encoding="utf-8") as fh:
    src_rows = [r for r in csv.reader(fh)][1:]
aux["check.dump_matches_csv"] = int(all(row[0] == q and list(row[1:]) == list(item_ids[t])
                                        for row, q, t in zip(src_rows, test_qids, raw_top))
                                    and len(src_rows) == len(test_qids))


def save_csv(path, rankings):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", *(f"item_id_{i}" for i in range(1, 11))])
        for q, ranking in zip(test_qids, rankings):
            writer.writerow([q, *(item_ids[i] for i in ranking)])
    tmp.replace(path)


for method in GRID:
    same = all((top_items(T_items, postprocess(T_items, T["final"], n_products, method, t, 0.0)) == raw_top).all()
               for t in TAUS)
    aux[f"check.{method}_w0_same_top10"] = int(same)
zero_csv = out_dir / "w0_check.csv"
save_csv(zero_csv, top_items(T_items, postprocess(T_items, T["final"], n_products, "dsm", 1.0, 0.0)))
aux["check.dsm_w0_csv_byte_identical_012"] = int(csv_base.exists() and filecmp.cmp(zero_csv, csv_base, shallow=False))
zero_csv.unlink()

# ---- tune grid: real-only competition (n=0) and the full test set
configs = [(m, t, w) for m in GRID for t in TAUS for w in GRID[m]]
tune = {}
for ci, (m, t, w) in enumerate(configs):
    for n in (0, FULL):
        r = {k: float(evaluate(k, "tune", n, m, t, w)["hits"].mean()) for k in KINDS}
        tune[(ci, n)] = r
        tag = "full" if n else "n0"
        for k in KINDS:
            aux[f"tg.{tag}.c{ci:02d}.{k}"] = r[k]
base_tune = {k: aux[f"base.tune.{k}"] for k in KINDS}
aux["tune.base.J"], aux["tune.base.Jp"] = J(base_tune), Jp(base_tune)

best = {}
for m in GRID:
    cand = [ci for ci, c in enumerate(configs) if c[0] == m
            and tune[(ci, FULL)]["seen"] >= base_tune["seen"] - 0.005]
    if cand:
        best[m] = max(cand, key=lambda ci: J(tune[(ci, FULL)]))
        aux[f"sel.{m}.config"] = best[m]
        aux[f"sel.{m}.tau"], aux[f"sel.{m}.weight"] = configs[best[m]][1], configs[best[m]][2]
        aux[f"sel.{m}.tune_J"] = J(tune[(best[m], FULL)])
        aux[f"sel.{m}.tune_Jp"] = Jp(tune[(best[m], FULL)])
winner = max(best, key=lambda m: J(tune[(best[m], FULL)])) if best else None
if winner is not None and J(tune[(best[winner], FULL)]) <= aux["tune.base.J"]:
    winner = None
aux["sel.final"] = {None: 0, "dsm": 1, "comp": 2}[winner]

# ---- selected configurations: size sweep (tune and holdout), holdout details, penalties, test stats
test_known_top10 = known_all[raw_top].mean()
test_known_top1 = known_all[raw_top[:, 0]].mean()
aux["test.base.top10_known"], aux["test.base.top1_known"] = float(test_known_top10), float(test_known_top1)
for k in KINDS:
    kn = known_for(k, "holdout")
    aux[f"hold.base.{k}.top10_known"] = float(kn[base[(k, 'holdout')]["top"]].mean())
    aux[f"hold.base.{k}.top1_known"] = float(kn[base[(k, 'holdout')]["top"][:, 0]].mean())
BINS = ((1, 1), (2, 3), (4, 10), (11, 10 ** 9))
final_holdout_top = {}
for m, ci in best.items():
    _, t, w = configs[ci]
    for s in SPLITS:
        for n in SIZES:
            r = {k: float(evaluate(k, s, n, m, t, w)["hits"].mean()) for k in KINDS}
            for k in KINDS:
                aux[f"sw.{m}.{s}.n{n}.{k}"] = r[k]
    for k in KINDS:
        res = evaluate(k, "holdout", FULL, m, t, w, want_pen=(k == "real"))
        b = base[(k, "holdout")]
        kn = known_for(k, "holdout")
        wins, losses, p = paired(res["hits"], b["hits"])
        pre = f"hd.{m}.{k}"
        aux[f"{pre}.wins"], aux[f"{pre}.losses"], aux[f"{pre}.p"] = wins, losses, p
        aux[f"{pre}.top10_changed"] = changed(res["top"], b["top"])
        aux[f"{pre}.top10_known_delta"] = float(kn[res["top"]].mean() - kn[b["top"]].mean())
        aux[f"{pre}.top1_known_delta"] = float(kn[res["top"][:, 0]].mean() - kn[b["top"][:, 0]].mean())
        aux[f"{pre}.recovered_11_30"] = int(((b["ranks"] > 10) & (b["ranks"] <= 30) & (res["ranks"] <= 10)).sum())
        aux[f"{pre}.lost_top10"] = int(((b["ranks"] <= 10) & (res["ranks"] > 10)).sum())
        if k == "real":
            for lo, hi in BINS:
                sel = (res["freq"] >= lo) & (res["freq"] <= hi)
                tag = f"f{lo}" if lo == hi else (f"f{lo}_{hi}" if hi < 10 ** 9 else f"f{lo}up")
                aux[f"pen.{m}.{tag}.share"] = float(sel.mean())
                aux[f"pen.{m}.{tag}.mean"] = float(res["pen"][sel].mean()) if sel.any() else 0.0
        if m == winner:
            final_holdout_top[k] = res["top"]
    S_t = postprocess(T_items, T["final"], n_products, m, t, w)
    top_t = top_items(T_items, S_t)
    aux[f"test.{m}.top10_changed"] = changed(top_t, raw_top)
    aux[f"test.{m}.top10_known_delta"] = float(known_all[top_t].mean() - test_known_top10)
    aux[f"test.{m}.top1_known_delta"] = float(known_all[top_t[:, 0]].mean() - test_known_top1)
    if m == winner:
        save_csv(out_dir / "test_final.csv", top_t)

# ---- predictions of the selected post-processing (or the baseline) for the locked scorer
src_preds, preds = runs / SRC / "preds", out_dir / "preds"
preds.mkdir(parents=True, exist_ok=True)
for k in KINDS:
    q = np.load(src_preds / f"{k}.npz")["query_ids"]
    top = final_holdout_top.get(k, base[(k, "holdout")]["top"])
    np.savez(preds / f"{k}.npz", query_ids=q, top10=item_ids[top])
shutil.copy(src_preds / "manifest.json", preds / "manifest.json")
if winner is None:
    shutil.copy(csv_src, out_dir / "test_final.csv")
aux["n_numbers"] = len(aux) + 1
(out_dir / "aux.json").write_text(json.dumps(aux, allow_nan=False))
print(f"post-processing study done: {len(aux)} numbers, final {winner}")
