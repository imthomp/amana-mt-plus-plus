# RQ3 procedure: implementation choices to confirm before the freeze (drafted 2026-12-09)

Code: `src/amanamt/procedure.py` (tested in `tests/test_procedure.py`), driver `scripts/rq3_loyo.py` (leave-one-year-out
on WMT20-23, results `results/rq3_loyo_dev*.csv`). The proposal (§4.2) and `notes/analysis_rules.md` fix the steps;
the choices below are mine and need Isaac's and Eric K. Ringger's OK before the tag `freeze-2026-12`. Each has a
default and the reason for it.

## A structural issue to decide first
Step 2 down-weights or drops whole protocol x year slices. **With one cheap slice per test set, nothing can be
dropped or reweighted, so the procedure equals stratification alone by construction.** In development, 6 of 10
pairs have one slice. On WMT24 the human cheap label for the MQM pair is ESA only (en-es). The RQ3 primary gain over
stratification can therefore only be non-zero where several cheap sources label the same test set: for WMT24 that
means ESA plus the LLM judges (on hold for GPU budget). Options:
1. Keep RQ3 as written and make the judges a precondition of the WMT24 test (run them before the final test).
2. Redefine the stratification unit more finely (e.g. annotator pool or campaign round within a protocol), so a
   single protocol still yields several slices.
3. Accept that the WMT24 primary result may be "no difference by construction" and say so in advance.
My recommendation: 1, and state 3 as the fallback in the rules now, before anyone sees WMT24.

## Choices (defaults in code)
| Choice | Default | Reason |
|---|---|---|
| Unit of comparison | items MQM labels; systems labelled by MQM and every slice; non-human | proposal: same metric set, systems and segments for every comparison |
| Statistic for every ranking | item-grouped untied pairwise accuracy | rules §10.6 |
| Combining slices | equal weight per slice, weighted mean of per-slice metric scores | stratification means a protocol counts once, not by volume |
| D1 | mean within-slice percentile of outputs identical to the reference (average ranks for ties); undefined below 20 such items | the proposal's definition; 20 keeps the mean from resting on a handful |
| D2 | mean agreement among BLEU, chrF, TER minus their mean agreement with the slice labels | "how much more a fixed reference set of metrics agree with each other than with the human labels" |
| Flag rule | D1 < t1 or D2 > t2 | one-sided: only a suspiciously bad slice is flagged |
| Drop vs down-weight | both in the grid; down-weight = 0.5 | rules §7: tuned by LOYO |
| All slices flagged | fall back to equal weights | the procedure always returns a ranking |
| Grid | t1 in {off, .5, .6, .7, .8}; t2 in {off, 0, .05, .10, .15}; mode in {drop, down} | coarse, fixed before tuning |
| Tuning objective | mean tau_b(procedure, MQM) over the training years' pairs | the RQ3 outcome itself |
| Ties in the objective | least intervention wins (no diagnostics first) | avoids flagging that does not help |
| Pooled comparator | per item, mean of slice labels z-scored within slice | the naive pooling the proposal describes |
| Bootstrap | source segments, same draw for every method, diagnostics recomputed per draw, 500 draws in development | the decision is part of the procedure, so its uncertainty is included |
| Step 3 (out of sample) | a metric-set option applied to every method (`--metric-set out_of_sample`) | it changes what is measured, not the comparison |
| Step 4 (calibration) | not implemented | optional in the proposal; no spans on most development cells |
