# Metric plan for AmanaMT++ (approved by Isaac 2026-12-02; advisor not yet consulted)

Scope: every WMT human evaluation 2006–2026, done right where AmanaMT v1/v2 went wrong.

## Decisions (Isaac, 2026-12-02: "i like your decision suggestions")
1. Lexical metrics (BLEU, chrF, chrF++, TER) are **ranked in Layer A** (each year's submitted metrics) and **not ranked in Layer B** (fixed set), where they are the D2 reference diagnostic.
2. LLM judge stage 1 decoding: **greedy** (deterministic, cheaper). Check which setting WMT26's Gemma baselines used and state it.
3. Downloads approved (~197 GB, `scripts/download_models.py`; exact revisions in `results/model_manifest.json`).

## Layer A: each year's submitted metrics (free)
WMT08–16 metrics-task results (`metric_scores.py`), WMT17–18 metrics packages, mtme WMT19–25, WMT26 organizers' predictions (`wmt/wmt26-mteval-data`; drop imputed nulls). Used for within-year analyses (the primary design for pre-MQM years) and for "was metric X trustworthy in its own era".

## Layer B: fixed set run on every judged output WMT06–26 (31)
| Family | Metrics | n |
|---|---|---|
| Lexical (D2, not ranked) | BLEU (SentencePiece tokenization for ja/zh/th/lo/my), chrF, chrF++, TER; sacrebleu signatures recorded | 4 |
| Embedding | BERTScore (mDeBERTa-v3-base, as v2), BLEURT-20 (lucadiliello/BLEURT-20 PyTorch port) | 2 |
| COMET | COMET-20, COMET-20-QE, COMET-22, UniTE (wmt22-unite-da), CometKiwi-22, CometKiwi-23 XL, CometKiwi-23 XXL | 7 |
| xCOMET | XL, XXL × (ref, QE) | 4 |
| MetricX | MetricX-23 XL (ref, QE); MetricX-24 hybrid Large, XL, XXL × (ref, QE) | 8 |
| LLM judges (WMT26 two-stage GEMBA-ESA, verbatim) | Gemma 4 31B IT, Gemma 4 12B IT, Qwen3.6-35B-A3B × (ref, QE) | 6 |
Extension (Isaac 2026-12-03: "keep the frontier model as an extension"): a frontier LLM judge on a subsample, same WMT26 GEMBA-ESA protocol; not part of the 31 and not in Layer B rankings; reuse WMT26's Gemini/GPT predictions where they exist; cost from the proposal's Claude estimate.
Optional: WMT23-era sentinel metrics (Perrella et al.) if a checkpoint is found.
Scored units: judged outputs WMT06–19 (≤ ~1.72M keys before text dedup), all mtme outputs WMT20–25, WMT26 outputs. No WMT24–26 human labels are read by scoring jobs (audited).

## Fixes for v1/v2 errors
| v1/v2 | AmanaMT++ |
|---|---|
| MetricX-24 input formatting bug | **Reproduction gate:** for every metric mtme already scored (COMET-22, CometKiwi, xCOMET, MetricX-23/24, BLEURT-20), our WMT22–23 scores must match mtme's within tolerance before a full run |
| BLEURT English-only port | BLEURT-20, also gated against mtme |
| GEMBA degenerate scores (Llama-8B, ad-hoc prompt) | WMT26 protocol verbatim, larger models; exclusion rule fixed in advance (parse-failure rate, score degeneracy); failures counted, never imputed |
| BLEU tokenization for ja/th/lo/my | SentencePiece tokenization there; signatures recorded |
| Training overlap checked after the fact | per metric × year `trained_on_labels` flag (start from v2's table); RQ1 sensitivity without flagged metrics |
| Min-max "Ensemble" as a metric | dropped |
| One checkpoint per family, sizes mixed | size series kept; one-per-family sensitivity so near-duplicates cannot drive a conclusion |
| Orientation assumed | declared per metric and audited (`src/amanamt/early.py`, `audit_bench.py`) |

## Jobs (each sized from a measured run + ≤25%)
1. Shared scoring tool in `~/tools/` (one interface per metric; dedup cache keyed by text hash; tests for orientation and the mtme reproduction gate). Also usable by mtsurvey (issue #6).
2. AM_textbuild (CPU): text table of judged keys (source/reference/output, SHA-256, dedup).
3. AM_metrictime / AM_judgetime (GPU): ~2,000 deduped items per model.
4. Full runs as per-year arrays; audit after each.

## Open
- Constituent-level protocols (WMT07–08): descriptive only, not metric-scored.
- WMT06 system outputs not staged: fetch from statmt.org, or WMT06 adequacy/fluency stays out of metric comparisons.
- Haitian Creole (WMT11): check each model's language coverage; score but flag if unsupported.
- mtsurvey applied section (after the WMT24 final test): metric-choice sensitivity of model rankings in its 30 languages.
