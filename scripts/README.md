# `scripts/` — baseline runner & experiment tracking

Phase 1 infrastructure for the NTCIR-19 SciClaimEval attempt (Linear **VAS-71**),
plus the GPT-4.1-mini zero-shot baseline runner (**VAS-70**).

## `run_baseline.py` — GPT-4.1-mini zero-shot baseline (Subtask 1)

Builds a `claim + caption + context + evidence-image` prompt per claim, asks
GPT-4.1-mini for `Supported` / `Refuted`, and writes predictions in the official
Task 1 format (`[{"claim_id", "pred_label"}]`).

**Costs nothing until you ask it to.** The `openai` client and image libraries are
imported lazily. `--dry-run` uses only the standard library to emit a well-formed
placeholder prediction file, so the full pipeline + output format can be validated
against `run_eval.py` with **no API key and no spend**.

```bash
# 1. Validate format/pipeline for free (bundled examples, no deps, no key)
python scripts/run_baseline.py --source file \
    --input examples/task1_ground_truth.json --evidence-dir examples \
    --dry-run --out results/preds/dryrun_task1.json
python run_eval.py --task task1 --pred_task1 results/preds/dryrun_task1.json

# 2. Real baseline once OPENAI_API_KEY + budget are approved (~$10-15 for full dev)
export OPENAI_API_KEY=...
python scripts/run_baseline.py --source hf --evidence-dir <evidence_root> \
    --out results/preds/gpt41mini_dev_task1.json

# 3. Cheap smoke test of the real path (5 claims)
python scripts/run_baseline.py --source hf --evidence-dir <evidence_root> \
    --limit 5 --out /tmp/smoke.json
```

Notes:
- Without `OPENAI_API_KEY` the real path exits cleanly with code 2 (no crash) — safe
  for unattended runs.
- `--evidence-dir` is the base directory that each record's `evi_path` is relative to
  (e.g. `tables_png/dev/val_tab_0001.png`). The dev evidence PNGs must be present
  there; missing images are counted and reported (the claim still gets a text-only
  prediction).
- Cost is estimated from token usage at the GPT-4.1-mini price constants in the
  script — update them if OpenAI pricing changes.

## `results_logger.py` — experiment tracking (no external tracker)

Appends one JSON line per run to `results/runs.jsonl` and regenerates
`results/RESULTS.md` (a leaderboard with the organizers' reference baselines pinned
at the top, so every run is read against the bar to beat: o4-mini 68.2 pair acc).

```bash
# Score an existing prediction file against gold and log it
python scripts/results_logger.py score --pred <preds.json> --gold <gold.json> \
    --run-name gpt41mini-zeroshot --model gpt-4.1-mini

# Rebuild the markdown table from runs.jsonl
python scripts/results_logger.py rebuild
```

`run_baseline.py` calls `log_run(...)` automatically on real (non-dry-run) runs.
`results/preds/` is gitignored (predictions are regenerable); `RESULTS.md` and
`runs.jsonl` are tracked.
