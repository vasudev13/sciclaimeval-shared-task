# Phase 1 — Dataset EDA & Eval Harness Report

_Generated for milestone **Phase 1: Setup & Explore** (Linear VAS-26 / VAS-27 / VAS-69 / VAS-71)._
_Reproduce with `python eda/explore_dataset.py` (after `pip install datasets scikit-learn pandas`)._

## 1. Data sources

| Asset | Location | Status |
| --- | --- | --- |
| Dev split | HF `alabnii/sciclaimeval-shared-task` | ✅ loads unauthenticated — **747** claims |
| Test split | HF `alabnii/sciclaimeval-shared-task-test` | ⛔ **gated** — needs `HF_TOKEN` + access request |
| Eval scripts | `run_eval.py` + `evaluation/eval_script.py` | ✅ runs (needs `scikit-learn`) |
| Example evidence | `examples/{tables,tables_png,figures,papers}/dev/` | ✅ present |

## 2. Schema (Subtask 1 — Claim Label Prediction)

Each record: `paper_id, claim_id, claim, label, caption, evi_type, evi_path,
context, domain, use_context, operation, paper_path, detail_others,
claim_id_pair, evi_path_original, license_name, license_url`.

- **label** ∈ {Supported, Refuted}
- **evi_type** ∈ {table, figure}; tables given as PNG (`evi_path`) **and** original `.tex`/`.html` (`evi_path_original`); figures PNG only.
- **claim_id_pair** ties one Supported and one Refuted record together — the metric is *pair accuracy* (both must be right).
- **use_context** ∈ {no, yes, other sources} — "other sources" means the full paper (`paper_path`) is needed.

Subtask 2 (Evidence Prediction) adds `sample_id, question, evidence_id_1,
evidence_id_2`; prediction = which evidence id supports the claim.

## 3. Dev split distributions (n = 747)

| Dimension | Counts |
| --- | --- |
| evi_type | table **482** (64.5%), figure **265** (35.5%) |
| label | Supported **395** (52.9%), Refuted **352** (47.1%) |
| domain | nlp **388**, peerj/medical **197**, ml **162** |
| use_context | no **494**, yes **148**, other sources **105** |

**operation** (how refuted evidence was made): Change the cell values 366,
Legend Swap 126, Swap rows or columns 106, Category Swap 46,
Supported_claim_only 43, Graph Flip 40, Graph Swap 20.

**evi_type × label:** table→{Supported 246, Refuted 236}, figure→{Supported 149, Refuted 116}.

**domain × evi_type:** nlp tables dominate (306); ml is figure-heavy (86 fig vs 76 tab); peerj balanced (100 tab / 97 fig).

**Pair structure:** 353 unique `claim_id_pair` values — 352 are clean
1-Supported + 1-Refuted pairs. The 353rd is the sentinel value `"no pair"`
holding **43 unpaired Supported-only** records (all `operation =
Supported_claim_only`; 33 figure / 10 table). These have no Refuted counterpart,
so they contribute to *individual* accuracy but not to *pair* accuracy — the
pair-accuracy harness must exclude `claim_id_pair == "no pair"`.

## 4. Eval harness verification

`python run_eval.py` on the bundled example files runs end-to-end and produces:

- **Task 1** — individual: acc 40.0, macro-F1 40.0; **pair_accuracy 50.0** (1/2 pairs)
- **Task 2** — accuracy 60.0 (3/5)

(These are the toy example files, not real predictions — they only confirm the
harness + metrics work. `scikit-learn` is a hard dependency, not in any
requirements file yet — see follow-up.)

## 5. Modeling implications (for Phase 1 baseline / later phases)

1. **Tables are the majority class (64.5%)** and have a structured source
   (`.tex`/`.html`) → Docling re-parsing (Phase 2) + Gemma table-entailment
   (Phase 4) target the largest slice. Figures (35.5%) stay vision-only (GPT).
2. **~14% of claims need the full paper** (`use_context = other sources`) → a
   naive image-only baseline has a hard ceiling; budget for a paper-context retriever.
3. **Label balance is ~53/47** → accuracy is meaningful, but the official
   metric is *pair accuracy*; optimize for getting both halves of a pair right.
4. **`operation` is a free error-analysis axis** — bucket baseline errors by
   operation (cell-value vs legend-swap vs graph-flip) for the Phase 1 error analysis (VAS-29).

## 6. Follow-ups surfaced

- Add a `requirements.txt` (`datasets`, `scikit-learn`, `pandas`) — eval has an undeclared `sklearn` dep.
- Obtain `HF_TOKEN` + request access to the gated test dataset before any test-set run.
- 43 Supported-only records carry `claim_id_pair == "no pair"`; confirm the harness excludes them from pair accuracy (they count only toward individual accuracy).
