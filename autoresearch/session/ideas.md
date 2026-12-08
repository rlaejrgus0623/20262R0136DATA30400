# Idea backlog (re-ranked after every few runs)

Format: [family/tier] idea — rationale — expected effect — cost.

1. [baseline/A] v10 config through the harness (001) + stage seeds 43/44 (002/003) — incumbent and noise
   floor — required — 3 × ~30 min (caches seeded from outputs_v10).
2. [E/A] Drop the MiniLM second reranker — settings unrecorded (reproducibility risk), linear weight was 0
   in v6 — keep if |dJ| ≤ noise — ~30 min.
3. [A] Final-stage ensemble: average of gbdt_bag+x and lgb_rank+x scores (rank-normalised) — different
   inductive biases (pointwise vs listwise) — +0.2–0.5%p — ~30 min.
4. [A] Training-weight mixture: proxy_unseen_share / seen_fraction used as training weights (J weights stay
   fixed) — the GBDT may under-weight real queries (real flat in v10) — ±0.3%p — ~30 min each.
5. [C] Cascade reranker trained on the system's own confusions: ELECTRA listwise training with negatives
   from the final stage's top-30 (same-category look-alikes), scoring only the top-30 → new feature —
   targets the largest loss (real ranking: 94% ceiling vs 74% R@10) — +1–2%p real — ~5 h (train fit +
   train all + score 27.9k × 30 pairs).
6. [C] Multi-view reranking: score (single review, product) pairs for the top-K with the existing reranker
   and aggregate (max/mean) — avoids truncating 5 reviews to ~50 tokens each — uncertain (out of the
   reranker's training distribution) — ~2 h for K=10.
7. [B] Product-side text for the reranker: features/description currently share 224 tokens with the title —
   try title + store + description-first ordering — small — needs re-scoring (B).
8. [C] Out-of-fold rerankers so the final stage learns from ~18k queries instead of 2k — strongest
   structural fix for the final stage, but 3–5 reranker trainings + scoring — likely beyond budget.
9. [D] Bi-encoder ensemble/retraining — candidate ceiling is already 94% → low priority.
