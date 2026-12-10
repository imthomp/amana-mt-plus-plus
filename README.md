# AmanaMT++

Isaac M. Thompson's MS thesis at BYU (advisor Eric K. Ringger). Question: can cheap human labels (crowd DA, DA+SQM, ESA, ESA^AI, cESA) reproduce the conclusions expert MQM labels give about MT metrics, and at what cost? The benchmark stratifies by protocol and year across WMT human evaluations (2006–2026; WMT10–25 scored so far). Work in progress: analysis rules in `notes/analysis_rules.md` are adopted but not yet frozen, and every result here is a development-year (WMT20–23) diagnostic.

**Held-out data:** WMT24–26 human labels are not read by any code in this repo until the freeze tag `freeze-2026-12`; the WMT24 test is run once after the freeze.

## Layout
| Path | What |
|---|---|
| `notes/analysis_rules.md` | Adopted analysis rules (preregistration; frozen by the tag `freeze-2026-12`). Its git history is the record of every change. |
| `notes/metric_plan.md` | Layer A (each year's submitted metrics) / Layer B (fixed metric set) plan. |
| `notes/rq3_procedure_design.md` | RQ3 procedure implementation choices to confirm before the freeze. |
| `notes/freeze_package.md` | Generated summary of development diagnostics (`scripts/freeze_package.py`). |
| `scripts/` | All analysis code (entry points). |
| `src/amanamt/` | Importable shared rules (`procedure`, `typology`, `early`, `metricfmt`, `wmtda`, `mtme`, ...). Scripts add `src/` to `sys.path`. |
| `tests/` | pytest (`python -m pytest`; CI runs `-m "not cluster"`). |
| `slurm/` | sbatch files (submit from the repo root; job names `AM_<desc>`). |
| `results/` | Small committed outputs: summaries, CSVs, `proposal_stats.json` (SSOT for every reported number), `mtscore_gate.json`. |

Metric scoring runs in a separate tool (`mtscore`, not yet public). Data come from the public WMT releases and Google's mt-metrics-eval; nothing here redistributes raw human judgments.

## Rules
- Every reported number: script → `results/proposal_stats.json` (or a results CSV) → generated macro or rendered document. Never typed.
- WMT24–26 human labels stay unopened until the freeze tag.
- Annotator IDs only as salted hashes; raw WorkerIds are never printed or committed.
