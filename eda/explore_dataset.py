#!/usr/bin/env python3
"""Phase 1 EDA for the SciClaimEval shared task dev split.

Pulls the dev dataset from HuggingFace and prints the distributions needed to
plan modeling (table vs figure split, label balance, domain mix, use_context,
operation types, and the claim-pair structure used by the pair-accuracy metric).

Usage:
    pip install datasets
    python eda/explore_dataset.py

The test split (alabnii/sciclaimeval-shared-task-test) is a *gated* HF dataset:
set HF_TOKEN (and request access on the Hub) before it will load.
"""
from collections import Counter, defaultdict

from datasets import load_dataset

DEV_REPO = "alabnii/sciclaimeval-shared-task"
TEST_REPO = "alabnii/sciclaimeval-shared-task-test"


def summarize(split):
    n = len(split)
    print(f"n = {n}")
    for col in ("evi_type", "label", "domain", "use_context"):
        print(f"  {col:12}: {dict(Counter(split[col]))}")
    print(f"  operation   : {Counter(split['operation']).most_common()}")

    # evidence-type x label and domain x evidence-type cross tabs
    print("  evi_type x label :", dict(Counter((r["evi_type"], r["label"]) for r in split)))
    print("  domain x evi_type:", dict(Counter((r["domain"], r["evi_type"]) for r in split)))

    # Claim-pair structure: pair accuracy needs both the Supported and Refuted
    # member of each claim_id_pair to be correct.
    pairs = defaultdict(list)
    for r in split:
        pairs[r["claim_id_pair"]].append(r["label"])
    balanced = sum(1 for v in pairs.values() if sorted(v) == ["Refuted", "Supported"])
    print(f"  unique claim_id_pair: {len(pairs)} | balanced (1 Supported + 1 Refuted): {balanced}")
    print(f"  pair sizes: {dict(Counter(len(v) for v in pairs.values()))}")


def main():
    print("=== DEV SPLIT ===")
    dev = load_dataset(DEV_REPO)["dev"]
    print("columns:", dev.column_names)
    summarize(dev)

    print("\n=== TEST SPLIT ===")
    try:
        test = load_dataset(TEST_REPO)
        for name, split in test.items():
            print(f"[{name}] n={len(split)} columns={split.column_names}")
            print(f"  has gold label column: {'label' in split.column_names}")
    except Exception as e:  # gated dataset / no token
        print(f"could not load (likely gated, set HF_TOKEN): {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
