# Worklog — autoresearch dec08

Every run: hypothesis, change, numbers, decision, why, lesson, next.

## Setup (2026-12-08)
- Harness: locked benchmark (`bench.py`) reproducing the v1–v10 split; locked scorer computing J from
  dumped predictions; firewall + air-gapped worker on SageMaker; client for the agent.
- Verified on the synthetic fixture: v9/v10 outputs byte-identical to the previous code; caches do not
  change results; the scorer's J equals the pipeline's internal holdout J; crash and aux leak tests return
  no text (exception class and our own frames only; text aux values dropped).
- Reproducibility gaps found while reading the course PDF: no single script for the v10 chain; the MiniLM
  second reranker (`outputs_v3b`) was trained with unrecorded settings; seeds lacked
  `np.random.seed`/`torch.cuda.manual_seed_all` (fixed). → first research items include removing the MiniLM
  dependency if its contribution is within noise, and a `reproduce.sh`.
