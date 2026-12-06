# AmanaMT++: the project in five sentences (Heilmeier-style)

Written 2026-12-05 from `proposal/main.tex`. Pilot numbers are from the proposal's generated macros (PilotXrSrcFullTau, PilotTauStarZhTwentyTwo, PilotXrCrowdFullTau); re-render from source before reusing in a paper.

1. **Problem:** MT metrics are judged by agreement with WMT human labels, but those labels mix protocols, years and annotators that can give conflicting verdicts on which metrics are reliable.
2. **Why it matters:** WMT organizers, metric developers, and anyone choosing a metric could be relying on rankings and findings that come from the labels rather than the metrics.
3. **Prior work:** Earlier studies compared protocols only on system rankings or kept a single label source, so no one has measured on matched data how protocol and year change metric conclusions, or which cheap labels can stand in for expert MQM.
4. **Solution:** A benchmark of WMT human labels with an evaluation procedure that accounts for protocol and year, frozen before testing, which also reports how many cheap labels are needed to match expert MQM.
5. **Evidence:** It's tested once on held-out WMT24 MQM rankings against pooled labels, and a pilot shows source-based DA nearly matches MQM (τ = .82, against MQM's own split-half τ* = .84) while crowd DA is anti-correlated (τ = −.48).
