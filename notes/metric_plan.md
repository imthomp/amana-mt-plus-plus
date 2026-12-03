# Fixed modern metric set + open LLM judge: run plan (DRAFT 2026-12-02, awaiting Isaac)

Nothing here is queued. Every GPU job below waits for Isaac's approval of §2, §4 and §7.

## 1. Why
- The frozen-rules draft compares label sources by τ_b over **one fixed common metric set**, and precision grows with the set's size (rules draft §3: `PowerMDEEnEs` vs `PowerMDEEnEsSubset`).
- WMT06–18 have only contemporaneous (mostly lexical, pre-neural) submitted metrics; WMT19–25 mtme sets have submitted metrics that differ from year to year. So no metric set is common across eras unless it is run.
- LLM judges are core (Isaac, 2026-11-30; WMT26 metrics findings rank unsupervised LLM judges 1–16). They must be run on WMT06–25; WMT26 reuses the organizers' predictions (`wmt/wmt26-mteval-data`, drop imputed nulls).

## 2. Proposed set (one entry per family × mode, largest size that fits the budget)
| # | Metric | Mode | Model (cached?) |
|---|---|---|---|
| 1 | COMET-22 | ref | Unbabel/wmt22-comet-da (cached) |
| 2 | CometKiwi-22 | QE | Unbabel/wmt22-cometkiwi-da (cached) |
| 3 | CometKiwi-23-XL | QE | Unbabel/wmt23-cometkiwi-da-xl (cached) |
| 4 | xCOMET-XL | ref | Unbabel/XCOMET-XL (cached) |
| 5 | xCOMET-XL | QE | same model, no reference |
| 6 | MetricX-24-hybrid-XL | ref | google/metricx-24-hybrid-xl-v2p6-bfloat16 (cached) |
| 7 | MetricX-24-hybrid-XL | QE | same model, no reference |
| 8 | BLEURT-20 | ref | not cached; PyTorch port needed (check it reproduces the TF scores on a sample) |
| 9 | Gemma 4 31B IT, GEMBA-ESA | ref | google/gemma-4-31B-it (not cached, ~62 GB) |
| 10 | Gemma 4 31B IT, GEMBA-ESA | QE | same |
| 11 | Gemma 4 12B IT, GEMBA-ESA | ref | google/gemma-4-12B-it (not cached) |
| 12 | Gemma 4 12B IT, GEMBA-ESA | QE | same |

- **D2 diagnostic set (not ranked):** BLEU, chrF, TER via sacrebleu with fixed, recorded signatures (rules draft: conditional D2, with/without ablation).
- **Extensions, not core:** XXL sizes (xCOMET-XXL, CometKiwi-23-XXL, MetricX-24-XXL: cached) as a size series; a frontier judge on a subsample.
- **Why these:** all are public, deterministic or seedable, cover ref-based and QE, and match WMT26's evaluated families, so results line up with the WMT26 findings.

## 3. Training-data overlap (blocks a clean RQ1 in some years)
Trained metrics saw WMT human labels from particular years. A metric trained on crowd DA of year *y* may agree with crowd DA in year *y* for that reason alone. Rule proposal: a per metric × year flag `trained_on_labels`; RQ1 is reported on the full set and, as a sensitivity, without flagged metrics in flagged years. The LLM judges and lexical metrics are unflagged. **Training years must be read from each metric's paper/model card before the flag table is written; not yet verified.**

## 4. What gets scored
- **WMT06–19 (statmt releases):** only **judged** outputs: upper bound ≈1.72M (year, pair, system, segment) keys from `early_judgments` + `da_judgments` (count by `scripts/` code at build time; RR and DA overlap in 2015–16 and will dedupe). Score each unique (source, reference, output) text once and join back by hash.
- **WMT20–25 (mtme):** every output in every mtme set (needed for the common set; mtme submitted scores are kept as a cross-check of our runs where the same metric exists, e.g. COMET-22, MetricX-24).
- **WMT24–26 human labels are not read by any of these jobs** (they score outputs only). An audit asserts the scoring scripts never open a human-score path for those years.
- **Gaps:** WMT06 outputs are not staged (only judgments): fetch from statmt.org or leave WMT06 adequacy/fluency out of metric comparisons. Constituent-level protocols (WMT07–08) judge phrases, not sentences: proposed **descriptive only, not metric-scored**. Haitian Creole (WMT11 featured task): check language support of each model; unsupported → scored but flagged.

## 5. Judge protocol
- Verbatim WMT26 two-stage GEMBA-ESA (`wmt-conference/wmt26-mteval/instructions/baseline-prompts.md`, findings App. E): stage 1 error spans, stage 2 0–100 score conditioned on spans; ref and QE templates.
- **Stage 1 decoding: greedy** (the protocol allows CoT at T 0.6 or greedy). Greedy is deterministic and far cheaper; the WMT26 Gemma baselines' setting should be checked so scores stay comparable.
- vLLM, fixed seed, recorded versions. Parse failures stay null and are counted; never imputed (WMT26 imputed system means).
- Stage 1 spans are kept: they make RQ2's judge-span extension free.

## 6. Jobs (in order; each sized from a measured run + ≤25%)
1. **AM_textbuild (CPU):** build the text table: per key, source/reference/output from the statmt and mtme releases, SHA-256 per text, dedupe; tests that each output line matches the judged system's file and that reference systems are excluded.
2. **Downloads (login node):** Gemma 4 31B IT and 12B IT, BLEURT-20 port, into the HF cache; checksums recorded.
3. **AM_metrictime / AM_judgetime (GPU, small):** ~2,000 deduped items per model to measure throughput and memory.
4. **Full runs** as job arrays by year (neural metrics, then judges), outputs per year under `~/nobackup/archive/amanamt_bench/modern_scores/`, rewritten atomically; audit after each (coverage = every judged key has a score or a logged reason; score ranges; no NaN; mtme cross-check).

## 7. Decisions for Isaac
1. Approve the 12-entry set (or change it). In particular: count ref and QE modes of one model as separate metrics (more entries, but correlated)?
2. Judge stage 1: greedy (recommended) or WMT26's CoT sampling?
3. Constituent protocols descriptive only; WMT06 outputs fetched or WMT06 dropped from metric comparisons?
4. OK to download Gemma 4 31B/12B (~86 GB in the HF cache)?
