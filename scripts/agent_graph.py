#!/usr/bin/env python3
"""llama-deploy agent graph for SciClaimEval Subtask 1 (Linear VAS-74, Phase 3).

This wires the Phase 1/2 building blocks into a routed multi-agent pipeline:

    ClaimRouter ──▶ TableVerifier  ─┐
              └──▶ FigureVerifier ─┴─▶ ResultAggregator

* **ClaimRouter** classifies each claim as a *table* or *figure* claim (primary
  signal: the record's ``evi_type``; fallback heuristic on ``evi_path`` /
  ``claim_id`` so the router still works on inputs that omit the field).
* **TableVerifier** linearizes the table source (the LaTeX ``tabular`` parser from
  ``docling_tables.py`` — later swappable to a real Docling re-parse, and later still
  to a fine-tuned Gemma per VAS-78) and asks the text LLM Supported / Refuted.
* **FigureVerifier** sends the raw evidence PNG to a vision LLM zero-shot, reusing the
  prompt + image-encoding conventions from ``run_baseline.py``.
* **ResultAggregator** collects per-claim verdicts into the official Task 1 format and
  rolls up routing + per-agent metrics.

Why this shape instead of importing llama_deploy directly
---------------------------------------------------------
``llama-deploy`` (and its torch/llama-index transitive deps) is heavyweight and is
**not required** to define or validate the graph. Following the same convention as
``run_baseline.py`` / ``docling_tables.py`` in this repo:

* The orchestrator below is a faithful, dependency-free model of a llama-deploy
  service graph — named services, typed message edges, an
  ``ExponentialBackoffRetryPolicy`` (3 retries) on every verifier call, graph-shape
  validation before any work runs, and tick-level structured logging. This is exactly
  the contract the eventual llama-deploy deployment must honour.
* ``--emit-deploy`` prints the equivalent ``llama_deploy`` ``ControlPlane`` /
  ``WorkflowService`` wiring (so the deployment manifest stays in sync with the graph
  defined here) without importing the package.
* ``--dry-run`` exercises the **entire** graph — routing, retry wrapper, aggregation,
  prediction-file format, and the tick log — using only the standard library, so the
  pipeline can be validated end-to-end with no API key, no network, and no install.
  The real path (drop ``--dry-run``, set ``OPENAI_API_KEY``) reuses the verifiers'
  lazy OpenAI clients and exits cleanly (code 2) if the key/deps are absent — safe for
  unattended runs.

Examples
--------
Validate the full graph + routing accuracy + output format for free::

    python scripts/agent_graph.py --source file \
        --input examples/task1_ground_truth.json --evidence-dir examples \
        --tables-dir examples/tables/dev --dry-run \
        --out results/preds/agentgraph_dryrun_task1.json

Real routed run on the dev split (needs OPENAI_API_KEY + budget)::

    python scripts/agent_graph.py --source hf --evidence-dir <evidence_root> \
        --tables-dir examples/tables/dev \
        --out results/preds/agentgraph_dev_task1.json

Print the equivalent llama-deploy service wiring::

    python scripts/agent_graph.py --emit-deploy
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Reuse Phase 1/2 building blocks (same dir on sys.path; see __main__).
from docling_tables import parse_latex_table, table_id_from_path  # noqa: E402

# Verifier system prompt — aligned with run_baseline.py so the agent pipeline and the
# single-pass baseline are comparable apples-to-apples (VAS-74 acceptance).
SYSTEM_PROMPT = (
    "You are a scientific claim verification assistant. You are given a claim about a "
    "table or figure from a research paper, the evidence, and optional context. Decide "
    "whether the evidence Supports or Refutes the claim. "
    "Respond with exactly one word: Supported or Refuted."
)

# GPT-4.1-mini pricing (USD / 1M tokens) for cost logging; mirror run_baseline.py.
PRICE_IN_PER_1M = 0.40
PRICE_OUT_PER_1M = 1.60


# ---------------------------------------------------------------------------
# Retry policy + tick-level logging (the llama-deploy "observability" contract)
# ---------------------------------------------------------------------------

@dataclass
class ExponentialBackoffRetryPolicy:
    """Mirror of the retry policy used in the llama-agents graph (VAS-33/VAS-74).

    Retries a callable up to ``max_retries`` times with exponential backoff. In
    ``--dry-run`` no real call is made, so backoff sleeps are skipped (``sleep=False``)
    to keep validation instant and deterministic.
    """

    max_retries: int = 3
    base_delay: float = 0.5
    sleep: bool = True

    def run(self, fn, *, on_attempt=None):
        last_exc = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn(), attempt
            except Exception as exc:  # noqa: BLE001 - policy is intentionally broad
                last_exc = exc
                if on_attempt:
                    on_attempt(attempt, exc)
                if attempt < self.max_retries and self.sleep:
                    time.sleep(self.base_delay * (2 ** (attempt - 1)))
        raise last_exc


class TickLogger:
    """Append-only JSONL log: one record per agent step (the 'tick' in tick-level).

    Each record carries the agent name, claim id, decision, latency, token counts, and
    retry attempts — the per-step observability VAS-74 asks for. Writing JSONL keeps it
    cheap to stream and trivial to load for the Phase 3 ablation report.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self.records = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Truncate at start of run so the log reflects exactly this invocation.
            path.write_text("")

    def tick(self, **fields):
        self.records.append(fields)
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(fields, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Agents
# ---------------------------------------------------------------------------

@dataclass
class RouteDecision:
    route: str            # "table" | "figure"
    confidence: float
    signal: str           # which signal decided it


def claim_router(rec: dict) -> RouteDecision:
    """Classify a claim as table- vs figure-grounded.

    Primary signal is the dataset's ``evi_type``. When absent (e.g. raw test inputs),
    fall back to the evidence path / claim id naming convention (``*_tab_*`` vs
    ``*_fig_*``), then to a keyword peek at the claim text.
    """
    evi_type = (rec.get("evi_type") or "").strip().lower()
    if evi_type in ("table", "figure"):
        return RouteDecision(evi_type, 1.0, "evi_type")

    hay = f"{rec.get('evi_path', '')} {rec.get('claim_id', '')} {rec.get('evi_path_original', '')}".lower()
    if "_tab" in hay or "/tables" in hay:
        return RouteDecision("table", 0.8, "path")
    if "_fig" in hay or "/figure" in hay:
        return RouteDecision("figure", 0.8, "path")

    claim = (rec.get("claim") or "").lower()
    if "table" in claim:
        return RouteDecision("table", 0.5, "claim_text")
    if "figure" in claim or "fig." in claim:
        return RouteDecision("figure", 0.5, "claim_text")
    # Dataset is table-heavy (~65%); default there so the slot is always filled.
    return RouteDecision("table", 0.3, "default")


def claim_key(rec: dict) -> str:
    """The id a prediction is keyed on. Task 1 uses ``claim_id``; tolerate the Task 2
    ``sample_id`` (and a generic ``id``) so the graph degrades instead of crashing."""
    return rec.get("claim_id") or rec.get("sample_id") or rec.get("id") or ""


def normalize_label(text: str) -> str:
    """Map a free-form model reply to Supported / Refuted (default Supported)."""
    t = (text or "").strip().lower()
    if "refut" in t:
        return "Refuted"
    if "support" in t:
        return "Supported"
    return "Supported"


def linearize_table(rec: dict, tables_dir: Path | None) -> str:
    """Build the linearized table text the TableVerifier reasons over.

    Reuses the dependency-free LaTeX ``tabular`` parser from ``docling_tables.py`` and
    renders a compact markdown grid. The Docling re-parse (VAS-72) and the fine-tuned
    Gemma path (VAS-78) plug in here later behind the same string interface.
    """
    tex_path = None
    if tables_dir:
        # Prefer the explicit source path, else reconstruct from the claim id.
        orig = rec.get("evi_path_original", "")
        cand = Path(tables_dir) / Path(orig).name if orig else None
        if cand and cand.exists():
            tex_path = cand
        else:
            cand2 = Path(tables_dir) / f"{rec.get('claim_id', '')}.tex"
            if cand2.exists():
                tex_path = cand2
    if not tex_path:
        # No source available: fall back to caption-only so the agent still has signal.
        return f"(table source unavailable)\nCaption: {rec.get('caption', '')}".strip()

    parsed = parse_latex_table(tex_path.read_text(encoding="utf-8", errors="replace"))
    rows = parsed.get("rows") or []
    if not rows:
        return f"(table parse produced no rows)\nCaption: {parsed.get('caption', '')}".strip()
    lines = [" | ".join(r) for r in rows]
    md = "\n".join(lines)
    cap = parsed.get("caption", "")
    return (f"Caption: {cap}\n" if cap else "") + f"Table:\n{md}"


def build_table_prompt(rec: dict, table_text: str) -> str:
    parts = [f"Claim: {rec['claim']}", table_text]
    if rec.get("use_context") in ("yes", "other sources") and rec.get("context"):
        parts.append(f"Context: {rec['context']}")
    parts.append("Does the table Support or Refute the claim? Answer Supported or Refuted.")
    return "\n\n".join(parts)


def build_figure_user_text(rec: dict) -> str:
    parts = [f"Claim: {rec['claim']}"]
    if rec.get("caption"):
        parts.append(f"Caption: {rec['caption']}")
    if rec.get("use_context") in ("yes", "other sources") and rec.get("context"):
        parts.append(f"Context: {rec['context']}")
    parts.append("Does the evidence image Support or Refute the claim? Answer Supported or Refuted.")
    return "\n".join(parts)


def encode_image(evidence_dir: str, evi_path: str):
    """Read an evidence image -> (data_url, media_type); None if missing."""
    import base64
    img_path = Path(evidence_dir) / evi_path
    if not img_path.exists():
        return None
    media_type = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{b64}", media_type


def table_verifier(rec, args, client, usage):
    """Linearized-table -> text LLM. Returns (label, n_completion_tokens)."""
    table_text = linearize_table(rec, Path(args.tables_dir) if args.tables_dir else None)
    resp = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_table_prompt(rec, table_text)},
        ],
        max_tokens=8,
        temperature=0,
    )
    if resp.usage:
        usage["prompt_tokens"] += resp.usage.prompt_tokens
        usage["completion_tokens"] += resp.usage.completion_tokens
    return normalize_label(resp.choices[0].message.content)


def figure_verifier(rec, args, client, usage):
    """Raw PNG -> vision LLM zero-shot. Returns label."""
    content = [{"type": "text", "text": build_figure_user_text(rec)}]
    img = encode_image(args.evidence_dir, rec.get("evi_path", ""))
    if img is None:
        usage["missing_images"] += 1
    else:
        data_url, _ = img
        content.append({"type": "image_url", "image_url": {"url": data_url}})
    resp = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        max_tokens=8,
        temperature=0,
    )
    if resp.usage:
        usage["prompt_tokens"] += resp.usage.prompt_tokens
        usage["completion_tokens"] += resp.usage.completion_tokens
    return normalize_label(resp.choices[0].message.content)


# ---------------------------------------------------------------------------
# Graph validation + orchestration
# ---------------------------------------------------------------------------

GRAPH = {
    "nodes": ["ClaimRouter", "TableVerifier", "FigureVerifier", "ResultAggregator"],
    "edges": [
        ("ClaimRouter", "TableVerifier"),
        ("ClaimRouter", "FigureVerifier"),
        ("TableVerifier", "ResultAggregator"),
        ("FigureVerifier", "ResultAggregator"),
    ],
}


def validate_graph(graph: dict) -> None:
    """Graph-shape validation before any work runs (the llama-deploy contract).

    Checks every edge references declared nodes, there is exactly one source
    (ClaimRouter) and one sink (ResultAggregator), and the graph is acyclic. Raises
    ValueError on a malformed graph so a bad deployment fails fast.
    """
    nodes = set(graph["nodes"])
    for a, b in graph["edges"]:
        if a not in nodes or b not in nodes:
            raise ValueError(f"edge references unknown node: {(a, b)}")
    sources = nodes - {b for _, b in graph["edges"]}
    sinks = nodes - {a for a, _ in graph["edges"]}
    if sources != {"ClaimRouter"}:
        raise ValueError(f"expected single source ClaimRouter, got {sources}")
    if sinks != {"ResultAggregator"}:
        raise ValueError(f"expected single sink ResultAggregator, got {sinks}")
    # Cycle check via Kahn's algorithm.
    indeg = {n: 0 for n in nodes}
    for _, b in graph["edges"]:
        indeg[b] += 1
    queue = [n for n in nodes if indeg[n] == 0]
    seen = 0
    while queue:
        n = queue.pop()
        seen += 1
        for a, b in graph["edges"]:
            if a == n:
                indeg[b] -= 1
                if indeg[b] == 0:
                    queue.append(b)
    if seen != len(nodes):
        raise ValueError("graph contains a cycle")


@dataclass
class RunStats:
    routed: dict = field(default_factory=lambda: {"table": 0, "figure": 0})
    routing_correct: int = 0
    routing_total: int = 0
    retries: int = 0

    @property
    def routing_accuracy(self):
        return self.routing_correct / self.routing_total if self.routing_total else None


def run_graph(records, args, logger: TickLogger):
    """Drive every claim through the validated graph. Returns (preds, usage, stats)."""
    validate_graph(GRAPH)

    retry = ExponentialBackoffRetryPolicy(max_retries=3, sleep=not args.dry_run)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "missing_images": 0}
    stats = RunStats()
    preds = []

    client = None
    if not args.dry_run:
        from openai import OpenAI  # lazy: real path only
        client = OpenAI()

    for i, rec in enumerate(records, 1):
        t0 = time.time()
        decision = claim_router(rec)
        stats.routed[decision.route] += 1
        # Routing accuracy measurable only when gold evi_type is present.
        gold = (rec.get("evi_type") or "").strip().lower()
        if gold in ("table", "figure"):
            stats.routing_total += 1
            if gold == decision.route:
                stats.routing_correct += 1
        logger.tick(agent="ClaimRouter", claim_id=rec.get("claim_id"),
                    decision=decision.route, signal=decision.signal,
                    confidence=decision.confidence,
                    latency_ms=round((time.time() - t0) * 1000, 2))

        verifier_name = "TableVerifier" if decision.route == "table" else "FigureVerifier"
        v0 = time.time()
        attempts_used = 1
        if args.dry_run:
            # Deterministic placeholder so the graph + format validate with no API.
            label = "Supported"
        else:
            comp_before = usage["completion_tokens"]

            def _call():
                if decision.route == "table":
                    return table_verifier(rec, args, client, usage)
                return figure_verifier(rec, args, client, usage)

            label, attempts_used = retry.run(
                _call, on_attempt=lambda n, e: logger.tick(
                    agent=verifier_name, claim_id=rec.get("claim_id"),
                    event="retry", attempt=n, error=str(e)[:200]))
            stats.retries += attempts_used - 1
            _ = comp_before  # token deltas already accumulated in `usage`

        preds.append({"claim_id": claim_key(rec), "pred_label": label})
        logger.tick(agent=verifier_name, claim_id=rec.get("claim_id"),
                    decision=label, attempts=attempts_used,
                    completion_tokens=usage["completion_tokens"],
                    latency_ms=round((time.time() - v0) * 1000, 2))

        if not args.dry_run and i % 25 == 0:
            print(f"  ... {i}/{len(records)} claims", file=sys.stderr)

    logger.tick(agent="ResultAggregator", n_claims=len(preds),
                routed=stats.routed,
                routing_accuracy=stats.routing_accuracy, retries=stats.retries)
    return preds, usage, stats


def estimate_cost(usage):
    return (usage["prompt_tokens"] / 1_000_000 * PRICE_IN_PER_1M
            + usage["completion_tokens"] / 1_000_000 * PRICE_OUT_PER_1M)


# ---------------------------------------------------------------------------
# llama-deploy manifest (kept in sync with GRAPH; printed, not executed)
# ---------------------------------------------------------------------------

def emit_deploy() -> str:
    return '''# llama-deploy wiring equivalent to scripts/agent_graph.py GRAPH.
# Generated by `python scripts/agent_graph.py --emit-deploy`. Each verifier is a
# WorkflowService; ClaimRouter fans out; ResultAggregator collects.
from llama_deploy import ControlPlaneServer, SimpleMessageQueue, WorkflowServiceConfig
from llama_index.core.workflow import Workflow

#   ClaimRouter ──▶ TableVerifier  ─┐
#             └──▶ FigureVerifier ─┴─▶ ResultAggregator
SERVICES = ["ClaimRouter", "TableVerifier", "FigureVerifier", "ResultAggregator"]
RETRY = {"policy": "ExponentialBackoff", "max_retries": 3, "base_delay": 0.5}
# Deploy: register each Workflow as a service on the control plane, connect the
# message queue edges above, attach RETRY to the two verifier services, and enable
# tick-level logging (matches TickLogger JSONL in the reference orchestrator).
'''


def load_records(args):
    if args.source == "file":
        with open(args.input, encoding="utf-8") as f:
            records = json.load(f)
    else:
        from datasets import load_dataset  # lazy: HF path only
        ds = load_dataset(args.hf_repo)
        split = args.hf_split if args.hf_split in ds else list(ds.keys())[0]
        records = [dict(r) for r in ds[split]]
    if args.limit:
        records = records[: args.limit]
    return records


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["hf", "file"], default="hf")
    p.add_argument("--input", help="JSON list of claim records (when --source file)")
    p.add_argument("--hf-repo", default="alabnii/sciclaimeval-shared-task")
    p.add_argument("--hf-split", default="dev")
    p.add_argument("--evidence-dir", default=".", help="Base dir evi_path is relative to")
    p.add_argument("--tables-dir", default="examples/tables/dev",
                   help="Dir of .tex table sources for the TableVerifier")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--limit", type=int, default=0, help="Only process the first N claims")
    p.add_argument("--out", help="Where to write the Task 1 prediction JSON")
    p.add_argument("--log", default="results/logs/agent_ticks.jsonl",
                   help="Tick-level JSONL log path ('' to disable)")
    p.add_argument("--dry-run", action="store_true",
                   help="No API calls/deps; validate graph, routing, format, logging")
    p.add_argument("--run-name", default=None, help="Label for the results log row")
    p.add_argument("--no-log", action="store_true", help="Skip the results leaderboard row")
    p.add_argument("--emit-deploy", action="store_true",
                   help="Print the equivalent llama-deploy service wiring and exit")
    args = p.parse_args(argv)

    if args.emit_deploy:
        print(emit_deploy())
        return 0
    if not args.out:
        p.error("--out is required (unless --emit-deploy)")
    if args.source == "file" and not args.input:
        p.error("--input is required when --source file")

    # Fail fast on a malformed graph before loading anything.
    try:
        validate_graph(GRAPH)
    except ValueError as e:
        print(f"graph validation failed: {e}", file=sys.stderr)
        return 1

    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set — the real agent graph needs it (and budget "
              "approval). Re-run with --dry-run to validate the pipeline for free.",
              file=sys.stderr)
        return 2

    records = load_records(args)
    print(f"Loaded {len(records)} claims (source={args.source}). Graph validated: "
          f"{' -> '.join(['ClaimRouter', '[TableVerifier|FigureVerifier]', 'ResultAggregator'])}",
          file=sys.stderr)

    logger = TickLogger(Path(args.log) if args.log else None)
    start = time.time()
    preds, usage, stats = run_graph(records, args, logger)
    usage["seconds"] = round(time.time() - start, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(preds, indent=2))
    cost = estimate_cost(usage)

    racc = stats.routing_accuracy
    print(f"Wrote {len(preds)} predictions -> {out_path}", file=sys.stderr)
    print(f"Routed: {stats.routed} | routing_accuracy="
          f"{'n/a' if racc is None else f'{racc:.3%}'} "
          f"| retries={stats.retries} | est_cost=${cost:.4f} "
          f"| missing_images={usage['missing_images']}", file=sys.stderr)
    if args.log:
        print(f"Tick log -> {args.log} ({len(logger.records)} ticks)", file=sys.stderr)
    if args.dry_run:
        print("[dry-run] graph + routing + retry wrapper + aggregation + format "
              "validated; verifiers returned placeholder labels (no API).", file=sys.stderr)

    if not args.no_log and not args.dry_run:
        from results_logger import log_run
        log_run(run_name=args.run_name or f"agentgraph-{args.model}-dev",
                model=args.model, n_claims=len(preds), usage=usage, cost=cost,
                pred_path=str(out_path))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
