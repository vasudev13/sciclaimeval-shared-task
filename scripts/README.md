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

## `docling_tables.py` — Docling table re-parse + quality comparison (VAS-72, Phase 2)

Re-parses each table evidence item two ways and compares them, writing structured
JSON per table + a roll-up report to `docling_tables/`:

1. **Provided representation** — a pure-stdlib LaTeX `tabular` parser turns the
   `examples/tables/dev/val_tab_*.tex` source into a rectangular cell grid (the table
   as it ships; the paper JSON stores only caption/name, no cell structure).
2. **Docling representation** — Docling's TableFormer model re-parses the rendered
   table PNG into a structured grid — the candidate that may *fix* multicolumn/
   multirow/rotated-header artefacts the raw LaTeX parse mangles.

```bash
# Validate parsing + output format for free (stdlib only, no docling install)
python scripts/docling_tables.py --dry-run \
    --tables-dir examples/tables/dev --png-dir examples/tables_png/dev \
    --out-dir docling_tables

# Real Docling re-parse (needs Python >= 3.10 + `pip install docling`)
pip install docling
python scripts/docling_tables.py \
    --tables-dir examples/tables/dev --png-dir examples/tables_png/dev \
    --out-dir docling_tables
```

Notes:
- **`docling` is gated like the API baseline.** It requires Python >= 3.10 (this repo's
  default env is 3.9.6) and pulls torch + the TableFormer weights (multi-GB). It is
  imported lazily; `--dry-run` runs the whole pipeline with the standard library only,
  and the real path exits cleanly with code 2 if docling is not installed — safe for
  unattended runs.
- Output: `docling_tables/<table_id>.json` holds both representations + a per-table
  diff; `docling_tables/COMPARISON.md` is the roll-up (verdict counts + per-table
  rows×cols). `verdict=differs` flags the tables where Docling reshaped the grid —
  the candidates to inspect for a fix vs. a Docling failure.
- Known noisy provided-LaTeX cases: `val_tab_0005` / `val_tab_0006` are single-column
  token-attention heatmaps (`\cellcolor{red!NN}` per word), not data tables — the
  comparison flags exactly this kind of table where structured re-parsing is expected
  to diverge most.

## `agent_graph.py` — routed multi-agent pipeline (VAS-74, Phase 3)

Wires the Phase 1/2 blocks into a routed graph and produces Task 1 predictions:

```
ClaimRouter ──▶ TableVerifier  ─┐
          └──▶ FigureVerifier ─┴─▶ ResultAggregator
```

- **ClaimRouter** routes on the record's `evi_type` (fallbacks: evidence path naming,
  then a claim-text keyword peek) — 100% routing accuracy on the bundled examples when
  `evi_type` is present.
- **TableVerifier** linearizes the LaTeX table source (reusing `docling_tables.py`'s
  parser; Docling re-parse and fine-tuned Gemma plug in behind the same string
  interface later — VAS-78) and asks the text LLM `Supported`/`Refuted`.
- **FigureVerifier** sends the raw evidence PNG to the vision LLM zero-shot (same
  prompt conventions as `run_baseline.py`, so agent-vs-single-pass is comparable).
- **ResultAggregator** writes the official Task 1 format and rolls up routing + metrics.

```bash
# Validate the whole graph (routing, retry, aggregation, format, tick log) for free
python scripts/agent_graph.py --source file \
    --input examples/task1_ground_truth.json --evidence-dir examples \
    --tables-dir examples/tables/dev --dry-run \
    --out results/preds/agentgraph_dryrun_task1.json
python run_eval.py --task task1 --pred_task1 results/preds/agentgraph_dryrun_task1.json

# Real routed run once OPENAI_API_KEY + budget are approved
export OPENAI_API_KEY=...
python scripts/agent_graph.py --source hf --evidence-dir <evidence_root> \
    --tables-dir examples/tables/dev \
    --out results/preds/agentgraph_dev_task1.json

# Print the equivalent llama-deploy service wiring (manifest stays in sync with GRAPH)
python scripts/agent_graph.py --emit-deploy
```

Notes:
- **Why no hard `llama-deploy` import.** llama-deploy + its torch/llama-index deps are
  heavyweight and aren't needed to define or validate the graph. The orchestrator is a
  faithful, dependency-free model of a llama-deploy service graph — named services,
  message edges, an `ExponentialBackoffRetryPolicy` (3 retries) on every verifier call,
  graph-shape validation (acyclic, single source/sink) before any work runs, and
  tick-level JSONL logging. `--emit-deploy` prints the real llama-deploy wiring so the
  deployment manifest stays in sync. Same convention as the other scripts: `--dry-run`
  is pure stdlib; the real path exits cleanly (code 2) if `OPENAI_API_KEY` is missing.
- **Tick log** (`results/logs/agent_ticks.jsonl`, `--log '' ` to disable): one JSON
  record per agent step — agent name, claim id, decision, signal, latency, token
  counts, retry attempts — the per-step observability the VAS-74 acceptance asks for.
  `results/logs/` is gitignored (regenerable).
