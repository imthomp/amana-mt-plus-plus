# AmanaMT++

Isaac M. Thompson's MS thesis (advisor Eric K. Ringger): can cheap human labels (crowd DA, ESA, cESA, LLM judges), corrected for protocol, year and annotator, reproduce the conclusions expert MQM labels give about MT metrics, and at what cost? The benchmark covers every WMT human evaluation 2006–2026. Private repo; nothing here is public until a lab workshop.

**Start at `notes/HANDOFF.md`** (CURRENT STATE block): live status, running jobs, open decisions.

## Layout
| Path | What |
|---|---|
| `notes/HANDOFF.md` | Current state only; read first. History in `notes/handoff_history.md`. |
| `PLAN.md` | Thesis plan (2026-11-17) with a status block pointing to the newer documents that govern. |
| `notes/analysis_rules.md` | Adopted analysis rules (freeze tag `freeze-2026-12` after advisor review). |
| `notes/metric_plan.md` | Layer A / Layer B metric plan (31-metric fixed set). |
| `notes/proposal_v2_checklist.md` | Every pending proposal edit, by section (apply after Eric's feedback). |
| `notes/v2_suggestions_*.md` | Evidence and build notes behind the checklist items. |
| `proposal/` | Thesis proposal (`main.tex`); `proposal_macros.tex` is generated, never hand-edited. |
| `scripts/` | All analysis code (entry points). |
| `src/amanamt/` | Importable shared rules: `early`, `metricfmt`, `wmtda`, `mtme`. Scripts add `src/` to `sys.path`. |
| `tests/` | pytest (`python -m pytest` from the repo root with the venv below). |
| `slurm/` | Every sbatch file. Submit from the repo root (`sbatch slurm/run_x.sbatch`); logs go to `results/logs/`. Job names `AM_<desc>`. |
| `results/` | Small, committed outputs: summaries, CSVs, `proposal_stats.json` (SSOT for proposal numbers), `mtscore_gate.json`, logs. |
| `reportkit.toml` | reportkit gates for the proposal (prose, lint, SSOT, PDF). |
| `code_check/`, `past_thesis_proposals/`, `archive/` | Local only (gitignored): 4.9 GB audit snapshots, other students' proposals, pre-git backups. |

## Outside the repo
- Data and large outputs: `~/nobackup/archive/amanamt_bench/` (judgment tables, `text/texts.parquet`, `modern_scores/`), raw releases in `~/nobackup/archive/wmt_raw/`, mt-metrics-eval in `~/nobackup/archive/mtme/`.
- Metric scoring: `~/tools/mtscore` (private `imthomp/mtscore`).
- Python: `~/projects/amana-mt/amana-mt/.venv/bin/python` for `scripts/`; `~/tools/mtscore/.venv` for scoring.

## Rules that apply everywhere
- Every number in the proposal or thesis: script → `results/proposal_stats.json` → generated macro. Never typed.
- WMT24–26 human labels stay unopened until the freeze tag.
- Annotator IDs only as salted hashes; never print or copy raw WorkerIds.
- No `/tmp`; scratch under `~/nobackup/archive/amanamt_bench/scratch_*`, deleted when done.
- Slurm: follow `/apps/instructions_for_ai_agents/BYU_ORC_AGENTS.md`. GPU jobs default to `--partition=dw,dwmatrix --qos=matrix --gres=gpu:a100:1 --exclude=dw-2-4`. Before submitting, compare start times with `sbatch --test-only` against `--partition=cs2 --qos=cs --gres=gpu:h100:1` (command-line options override the script) and use whichever starts first. H100/H200 work; B200 does not (torch 2.6+cu124). `m13h`/`eng` H200 need qos `normal` and were days out on 2026-12-04. CPU jobs hold no GPU. Time limits = measured + ≤ 25%.
