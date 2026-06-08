#!/usr/bin/env python3
"""GPT-4.1-mini zero-shot baseline for SciClaimEval Subtask 1 (claim label prediction).

This is the Phase 1 baseline runner (Linear VAS-70, infra from VAS-71). It builds a
claim + evidence-image prompt for every dev claim, asks GPT-4.1-mini to return
Supported / Refuted, writes predictions in the official Task 1 format, and appends a
run record (accuracy/cost/timestamp) to the results log.

Design goals
------------
* **Costs nothing until you ask it to.** The OpenAI client and image libraries are
  imported lazily; ``--dry-run`` produces a deterministic placeholder prediction file
  using only the standard library, so the whole pipeline + output format can be
  validated end-to-end (against ``run_eval.py``) without an API key or paid call.
* **One command to run the real baseline** once budget is approved: set
  ``OPENAI_API_KEY`` and drop ``--dry-run``.

Examples
--------
Validate format/pipeline on the bundled examples, no deps, no key::

    python scripts/run_baseline.py --source file \
        --input examples/task1_ground_truth.json --evidence-dir examples \
        --dry-run --out results/preds/dryrun_task1.json

Real baseline on the full dev split (needs OPENAI_API_KEY + evidence PNGs)::

    python scripts/run_baseline.py --source hf --evidence-dir <evidence_root> \
        --out results/preds/gpt41mini_dev_task1.json

Smoke-test the real path cheaply (5 claims)::

    python scripts/run_baseline.py --source hf --evidence-dir <evidence_root> \
        --limit 5 --out /tmp/smoke.json
"""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

# GPT-4.1-mini pricing (USD per 1M tokens), used only for cost estimation/logging.
# Update if OpenAI changes pricing.
PRICE_IN_PER_1M = 0.40
PRICE_OUT_PER_1M = 1.60

SYSTEM_PROMPT = (
    "You are a scientific claim verification assistant. You are given a claim about a "
    "table or figure from a research paper, the evidence as an image, and optional "
    "context. Decide whether the evidence Supports or Refutes the claim. "
    "Respond with exactly one word: Supported or Refuted."
)


def build_user_text(rec):
    """Assemble the textual half of the prompt from a claim record."""
    parts = [f"Claim: {rec['claim']}"]
    caption = rec.get("caption")
    if caption:
        parts.append(f"Caption: {caption}")
    # Context is only meaningful when the claim opted into it.
    if rec.get("use_context") in ("yes", "other sources") and rec.get("context"):
        parts.append(f"Context: {rec['context']}")
    parts.append("Does the evidence image Support or Refute the claim? Answer Supported or Refuted.")
    return "\n".join(parts)


def load_records(args):
    """Return a list of claim dicts from either a JSON file or the HF dev split."""
    if args.source == "file":
        with open(args.input, encoding="utf-8") as f:
            records = json.load(f)
    else:
        from datasets import load_dataset  # lazy: only needed for the HF path

        ds = load_dataset(args.hf_repo)
        split = args.hf_split if args.hf_split in ds else list(ds.keys())[0]
        records = [dict(r) for r in ds[split]]
    if args.limit:
        records = records[: args.limit]
    return records


def normalize_label(text):
    """Map a free-form model reply to Supported / Refuted (default Supported)."""
    t = (text or "").strip().lower()
    if "refut" in t:
        return "Refuted"
    if "support" in t:
        return "Supported"
    # Unparseable reply: fall back to the majority dev label so the slot is filled.
    return "Supported"


def encode_image(evidence_dir, evi_path):
    """Read an evidence image and return (data_url, media_type). None if missing."""
    img_path = Path(evidence_dir) / evi_path
    if not img_path.exists():
        return None
    media_type = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{b64}", media_type


def predict_dry_run(records, evidence_dir):
    """Deterministic, no-API predictions used to validate the pipeline + format."""
    preds = []
    for rec in records:
        # Trivial heuristic so output is well-formed; not meant to be accurate.
        preds.append({"claim_id": rec["claim_id"], "pred_label": "Supported"})
    return preds, {"prompt_tokens": 0, "completion_tokens": 0, "missing_images": 0}


def predict_openai(records, args):
    """Call GPT-4.1-mini per claim. Returns (predictions, usage_stats)."""
    from openai import OpenAI  # lazy: only needed for the real path

    client = OpenAI()
    preds = []
    prompt_tokens = completion_tokens = missing = 0
    for i, rec in enumerate(records, 1):
        content = [{"type": "text", "text": build_user_text(rec)}]
        img = encode_image(args.evidence_dir, rec.get("evi_path", ""))
        if img is None:
            missing += 1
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
        label = normalize_label(resp.choices[0].message.content)
        preds.append({"claim_id": rec["claim_id"], "pred_label": label})
        if resp.usage:
            prompt_tokens += resp.usage.prompt_tokens
            completion_tokens += resp.usage.completion_tokens
        if i % 25 == 0:
            print(f"  ... {i}/{len(records)} claims", file=sys.stderr)
    return preds, {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "missing_images": missing,
    }


def estimate_cost(usage):
    return (
        usage["prompt_tokens"] / 1_000_000 * PRICE_IN_PER_1M
        + usage["completion_tokens"] / 1_000_000 * PRICE_OUT_PER_1M
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["hf", "file"], default="hf")
    p.add_argument("--input", help="JSON list of claim records (when --source file)")
    p.add_argument("--hf-repo", default="alabnii/sciclaimeval-shared-task")
    p.add_argument("--hf-split", default="dev")
    p.add_argument("--evidence-dir", default=".", help="Base dir that evi_path is relative to")
    p.add_argument("--model", default="gpt-4.1-mini")
    p.add_argument("--limit", type=int, default=0, help="Only process the first N claims")
    p.add_argument("--out", required=True, help="Where to write the Task 1 prediction JSON")
    p.add_argument("--dry-run", action="store_true", help="No API calls; emit placeholder predictions")
    p.add_argument("--run-name", default=None, help="Label for the results log row")
    p.add_argument("--no-log", action="store_true", help="Skip appending to the results log")
    args = p.parse_args()

    if args.source == "file" and not args.input:
        p.error("--input is required when --source file")

    records = load_records(args)
    print(f"Loaded {len(records)} claims (source={args.source}).", file=sys.stderr)

    if args.dry_run:
        preds, usage = predict_dry_run(records, args.evidence_dir)
    else:
        if not os.environ.get("OPENAI_API_KEY"):
            print(
                "OPENAI_API_KEY is not set — the real baseline needs it (and budget "
                "approval). Re-run with --dry-run to validate the pipeline for free.",
                file=sys.stderr,
            )
            return 2
        start = time.time()
        preds, usage = predict_openai(records, args)
        usage["seconds"] = round(time.time() - start, 1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(preds, indent=2))
    cost = estimate_cost(usage)
    print(
        f"Wrote {len(preds)} predictions -> {out_path} "
        f"(est. cost ${cost:.4f}, missing_images={usage.get('missing_images', 0)})",
        file=sys.stderr,
    )

    if not args.no_log and not args.dry_run:
        from results_logger import log_run

        log_run(
            run_name=args.run_name or f"{args.model}-zeroshot-dev",
            model=args.model,
            n_claims=len(preds),
            usage=usage,
            cost=cost,
            pred_path=str(out_path),
        )
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
