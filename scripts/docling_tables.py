#!/usr/bin/env python3
"""Docling table re-parsing pipeline + quality comparison (Linear VAS-72, Phase 2).

The SciClaimEval table evidence ships as raw LaTeX source (``examples/tables/dev/
val_tab_*.tex``) plus a rendered PNG (``examples/tables_png/dev/val_tab_*.png``).
The provided paper JSON only stores the caption/name for each table — there is **no
provided cell-level structured representation**. This script builds one two ways and
compares them:

1. **Provided representation** — a pure-stdlib LaTeX ``tabular`` parser that turns the
   ``.tex`` source into a rectangular cell grid (the "as-shipped" structure).
2. **Docling representation** — Docling's TableFormer model re-parses the table image
   (or a PDF) into a structured grid. This is the candidate that may *fix* parsing
   artefacts the LaTeX/PNG path gets wrong (merged cells, rotated headers, math).

For every table it writes ``docling_tables/<table_id>.json`` (both representations +
a per-table diff) and a roll-up ``docling_tables/COMPARISON.md`` answering the VAS-72
acceptance question: how many tables does Docling change/improve, and where does it
also fail?

Design goals (matches ``run_baseline.py`` conventions)
------------------------------------------------------
* **Costs nothing / needs no heavy deps until you ask.** ``docling`` (torch + the
  TableFormer weights, multi-GB) is imported lazily. ``--dry-run`` uses only the
  standard library: it parses the LaTeX, emits well-formed structured JSON, and writes
  the comparison report with the Docling column marked ``not-run`` — so the discovery,
  parsing, and output format can be validated end-to-end with no install.
* **One command for the real pass** once ``pip install docling`` has run: drop
  ``--dry-run``. Without docling installed the real path exits cleanly (code 2), never
  crashes — safe for unattended runs.

Examples
--------
Validate parsing + output format for free on the bundled dev tables::

    python scripts/docling_tables.py --dry-run \
        --tables-dir examples/tables/dev --png-dir examples/tables_png/dev \
        --out-dir docling_tables

Real Docling re-parse once the dep is installed::

    pip install docling
    python scripts/docling_tables.py \
        --tables-dir examples/tables/dev --png-dir examples/tables_png/dev \
        --out-dir docling_tables
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# LaTeX tabular -> cell grid (the "provided" representation; pure stdlib)
# ---------------------------------------------------------------------------

# LaTeX macros that wrap a single argument we want to keep the content of.
_WRAP_MACROS = ("textbf", "textit", "textcolor", "emph", "underline", "texttt",
                "mathbf", "mathrm", "text", "hl", "ul", "so")
# Bare control sequences (no argument consumed) we simply delete.
_DROP_TOKENS = (
    r"\\toprule", r"\\midrule", r"\\bottomrule", r"\\hline", r"\\cline\{[^}]*\}",
    r"\\centering", r"\\uparrow", r"\\downarrow", r"\\times", r"\\pm", r"\\%",
    r"\\rowcolor\{[^}]*\}", r"\\cellcolor\{[^}]*\}", r"\\rot",
)


def _strip_latex_cell(cell: str) -> str:
    """Reduce one LaTeX cell to readable plain text."""
    s = cell.strip()
    # \multicolumn{n}{spec}{content} -> content (the value spans n cols)
    s = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{", "", s)
    # \multirow{n}{*}{content} -> content
    s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{", "", s)
    # \textbf{x}, \textcolor{blue}{x}, ... -> x  (run a few passes for nesting)
    for _ in range(3):
        for macro in _WRAP_MACROS:
            if macro == "textcolor":
                s = re.sub(r"\\textcolor\{[^}]*\}\{([^{}]*)\}", r"\1", s)
            else:
                s = re.sub(r"\\%s\{([^{}]*)\}" % macro, r"\1", s)
    for tok in _DROP_TOKENS:
        s = re.sub(tok, "", s)
    s = s.replace("$", "").replace("\\&", "&")
    s = re.sub(r"\\[a-zA-Z]+", "", s)          # any leftover bare macros
    s = s.replace("{", "").replace("}", "")
    # xcolor residue from heatmap tables: `red!13.6`, `white!0`, standalone lengths.
    s = re.sub(r"\b[a-zA-Z]+!\d+(?:\.\d+)?", "", s)
    s = re.sub(r"\bCJK\*?UTF8\w+", "", s)
    s = re.sub(r"\b\d+(?:\.\d+)?pt\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_latex_table(tex: str) -> dict:
    """Parse a standalone LaTeX table into a structured grid.

    Returns ``{rows, n_rows, n_cols, header, caption, parse_ok, note}``.
    Best-effort and dependency-free; handles the booktabs/multicolumn/multirow
    style used by the SciClaimEval dev tables.
    """
    caption = ""
    mcap = re.search(r"\\caption\{(.*?)\}\s*\n", tex, re.S)
    if mcap:
        caption = _strip_latex_cell(mcap.group(1))[:300]

    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex, re.S)
    if not m:
        return {"rows": [], "n_rows": 0, "n_cols": 0, "header": [], "caption": caption,
                "parse_ok": False, "note": "no tabular environment found"}
    body = m.group(1)
    # Drop the caption so it doesn't leak into the last cell.
    body = re.sub(r"\\caption\{.*?\}", "", body, flags=re.S)

    rows = []
    for raw_row in re.split(r"\\\\", body):
        raw_row = raw_row.strip()
        if not raw_row:
            continue
        # Skip rows that are only rules/whitespace once stripped.
        cells = [_strip_latex_cell(c) for c in raw_row.split("&")]
        if not any(cells):
            continue
        rows.append(cells)

    n_cols = max((len(r) for r in rows), default=0)
    header = rows[0] if rows else []
    return {
        "rows": rows,
        "n_rows": len(rows),
        "n_cols": n_cols,
        "header": header,
        "caption": caption,
        "parse_ok": len(rows) > 0 and n_cols > 0,
        "note": "",
    }


# ---------------------------------------------------------------------------
# Docling re-parse (lazy, heavy dep)
# ---------------------------------------------------------------------------

def docling_parse(source_path: Path) -> dict:
    """Re-parse a table image/PDF with Docling. Imports docling lazily.

    Returns ``{rows, n_rows, n_cols, markdown, parse_ok, note}`` or raises
    ImportError if docling is not installed (the caller turns that into a clean exit).
    """
    from docling.document_converter import DocumentConverter  # noqa: lazy import

    conv = DocumentConverter()
    result = conv.convert(str(source_path))
    doc = result.document
    tables = getattr(doc, "tables", []) or []
    if not tables:
        return {"rows": [], "n_rows": 0, "n_cols": 0, "markdown": "",
                "parse_ok": False, "note": "docling found no table in source"}
    table = tables[0]
    rows = []
    try:
        df = table.export_to_dataframe()
        rows.append([str(c) for c in df.columns])
        for _, r in df.iterrows():
            rows.append([str(c) for c in r.tolist()])
        markdown = df.to_markdown(index=False)
    except Exception as e:  # pragma: no cover - depends on docling internals
        markdown = ""
        rows = []
        return {"rows": rows, "n_rows": 0, "n_cols": 0, "markdown": markdown,
                "parse_ok": False, "note": f"docling export failed: {e}"}
    n_cols = max((len(r) for r in rows), default=0)
    return {"rows": rows, "n_rows": len(rows), "n_cols": n_cols,
            "markdown": markdown, "parse_ok": len(rows) > 0, "note": ""}


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def compare(provided: dict, docling: dict | None) -> dict:
    """Compare the LaTeX-provided grid against the Docling grid."""
    if docling is None:
        return {"docling_run": False, "verdict": "not-run",
                "dim_match": None, "delta_rows": None, "delta_cols": None}
    dr = docling["n_rows"] - provided["n_rows"]
    dc = docling["n_cols"] - provided["n_cols"]
    dim_match = (dr == 0 and dc == 0)
    if not docling["parse_ok"]:
        verdict = "docling-failed"
    elif dim_match:
        verdict = "agree"
    else:
        # Docling produced a differently-shaped grid: candidate fix or candidate error.
        verdict = "differs"
    return {"docling_run": True, "verdict": verdict, "dim_match": dim_match,
            "delta_rows": dr, "delta_cols": dc}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def table_id_from_path(p: Path) -> str:
    return p.stem  # e.g. val_tab_0001


def run(tables_dir: Path, png_dir: Path, out_dir: Path, dry_run: bool,
        limit: int | None) -> int:
    tex_files = sorted(tables_dir.glob("*.tex"))
    if limit:
        tex_files = tex_files[:limit]
    if not tex_files:
        print(f"No .tex tables found under {tables_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    docling_available = True
    rows_summary = []

    for tex_path in tex_files:
        tid = table_id_from_path(tex_path)
        provided = parse_latex_table(tex_path.read_text(encoding="utf-8", errors="replace"))

        docling_rep = None
        if not dry_run and docling_available:
            png_path = png_dir / f"{tid}.png"
            source = png_path if png_path.exists() else None
            if source is None:
                docling_rep = {"rows": [], "n_rows": 0, "n_cols": 0, "markdown": "",
                               "parse_ok": False, "note": "no PNG render found"}
            else:
                try:
                    docling_rep = docling_parse(source)
                except ImportError:
                    print("docling not installed; install with `pip install docling` "
                          "to run the real re-parse. Exiting cleanly (code 2).",
                          file=sys.stderr)
                    return 2
                except Exception as e:  # robustness for unattended runs
                    docling_rep = {"rows": [], "n_rows": 0, "n_cols": 0, "markdown": "",
                                   "parse_ok": False, "note": f"docling error: {e}"}

        cmp = compare(provided, docling_rep)
        record = {
            "table_id": tid,
            "source_tex": str(tex_path),
            "source_png": str(png_dir / f"{tid}.png"),
            "provided_latex": provided,
            "docling": docling_rep,
            "comparison": cmp,
        }
        (out_dir / f"{tid}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
        rows_summary.append((tid, provided, docling_rep, cmp))

    _write_comparison_md(out_dir, rows_summary, dry_run)
    print(f"Wrote {len(rows_summary)} table records + COMPARISON.md to {out_dir}/")
    if dry_run:
        print("[dry-run] LaTeX parsing + output format validated; Docling column = not-run.")
    return 0


def _write_comparison_md(out_dir: Path, rows_summary, dry_run: bool) -> None:
    n = len(rows_summary)
    parse_ok = sum(1 for _, p, _, _ in rows_summary if p["parse_ok"])
    verdicts = {}
    for _, _, _, c in rows_summary:
        verdicts[c["verdict"]] = verdicts.get(c["verdict"], 0) + 1

    lines = [
        "# Docling Table Re-parsing — Quality Comparison (VAS-72)",
        "",
        f"- Tables processed: **{n}**",
        f"- LaTeX `tabular` parsed OK (provided representation): **{parse_ok}/{n}**",
        f"- Mode: **{'dry-run (Docling not executed)' if dry_run else 'Docling real re-parse'}**",
        "",
        "## Verdict counts",
        "",
        "| verdict | count | meaning |",
        "|---|---|---|",
        "| agree | %d | Docling grid dims == LaTeX grid dims |" % verdicts.get("agree", 0),
        "| differs | %d | Docling reshaped the table (candidate fix or candidate error — inspect) |" % verdicts.get("differs", 0),
        "| docling-failed | %d | Docling could not extract a table |" % verdicts.get("docling-failed", 0),
        "| not-run | %d | dry-run / no Docling |" % verdicts.get("not-run", 0),
        "",
        "## Per-table",
        "",
        "| table_id | provided rows×cols | docling rows×cols | verdict | note |",
        "|---|---|---|---|---|",
    ]
    for tid, prov, doc, cmp in rows_summary:
        prov_dim = f"{prov['n_rows']}×{prov['n_cols']}"
        if doc is None:
            doc_dim = "—"
            note = ""
        else:
            doc_dim = f"{doc['n_rows']}×{doc['n_cols']}"
            note = doc.get("note", "")
        lines.append(f"| {tid} | {prov_dim} | {doc_dim} | {cmp['verdict']} | {note} |")
    lines += [
        "",
        "## How to read this",
        "",
        "`differs` rows are the interesting ones: Docling produced a different grid shape "
        "than the raw LaTeX parse. These are the candidate cases where structured "
        "re-parsing either **fixes** a messy multicolumn/multirow table or **fails** on a "
        "complex layout — open the corresponding `docling_tables/<table_id>.json` to judge "
        "each one against the PNG render.",
        "",
        "_Regenerate: `python scripts/docling_tables.py --tables-dir examples/tables/dev "
        "--png-dir examples/tables_png/dev --out-dir docling_tables` "
        "(add `--dry-run` to skip Docling)._",
    ]
    (out_dir / "COMPARISON.md").write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables-dir", default="examples/tables/dev",
                    help="Directory of .tex table sources (default: examples/tables/dev)")
    ap.add_argument("--png-dir", default="examples/tables_png/dev",
                    help="Directory of rendered table PNGs (default: examples/tables_png/dev)")
    ap.add_argument("--out-dir", default="docling_tables",
                    help="Output directory for structured JSON + COMPARISON.md")
    ap.add_argument("--dry-run", action="store_true",
                    help="Parse LaTeX + write outputs using only the stdlib; skip Docling")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N tables (smoke test)")
    args = ap.parse_args(argv)
    return run(Path(args.tables_dir), Path(args.png_dir), Path(args.out_dir),
               args.dry_run, args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
