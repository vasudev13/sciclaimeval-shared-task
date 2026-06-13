# Docling Table Re-parsing — Quality Comparison (VAS-72)

- Tables processed: **9**
- LaTeX `tabular` parsed OK (provided representation): **9/9**
- Mode: **dry-run (Docling not executed)**

## Verdict counts

| verdict | count | meaning |
|---|---|---|
| agree | 0 | Docling grid dims == LaTeX grid dims |
| differs | 0 | Docling reshaped the table (candidate fix or candidate error — inspect) |
| docling-failed | 0 | Docling could not extract a table |
| not-run | 9 | dry-run / no Docling |

## Per-table

| table_id | provided rows×cols | docling rows×cols | verdict | note |
|---|---|---|---|---|
| val_tab_0001 | 20×11 | — | not-run |  |
| val_tab_0002 | 20×11 | — | not-run |  |
| val_tab_0005 | 5×1 | — | not-run |  |
| val_tab_0006 | 5×1 | — | not-run |  |
| val_tab_0042 | 5×3 | — | not-run |  |
| val_tab_0093 | 6×3 | — | not-run |  |
| val_tab_0306 | 5×9 | — | not-run |  |
| val_tab_1591 | 5×9 | — | not-run |  |
| val_tab_1603 | 6×3 | — | not-run |  |

## How to read this

`differs` rows are the interesting ones: Docling produced a different grid shape than the raw LaTeX parse. These are the candidate cases where structured re-parsing either **fixes** a messy multicolumn/multirow table or **fails** on a complex layout — open the corresponding `docling_tables/<table_id>.json` to judge each one against the PNG render.

_Regenerate: `python scripts/docling_tables.py --tables-dir examples/tables/dev --png-dir examples/tables_png/dev --out-dir docling_tables` (add `--dry-run` to skip Docling)._
