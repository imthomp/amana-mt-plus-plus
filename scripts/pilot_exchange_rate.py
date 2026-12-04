"""Exchange-rate pilot on WMT22 zh-en (development year; the only set with MQM, crowd DA and
source-based DA on the same segments). No procedure is applied: this measures RAW cheap labels.
For budget B (number of source segments, all their labelled outputs), sample sources, compute
each metric's flattened segment-level Spearman rho against the cheap label, and take Kendall tau
between that metric-score vector and the full-MQM vector. Repeated over random samples.
Target line: tau* for WMT22 zh-en from pilot_tau_star.py (read from proposal_stats.json).
Usage: python pilot_exchange_rate.py <mt-metrics-eval-v2 root>
"""
import json, sys, csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, kendalltau
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); from amanamt.mtme import read_seg, metric_files

ROOT = Path(__file__).resolve().parents[1]; MT = Path(sys.argv[1]) / "wmt22"; LP = "zh-en"
NREP = 200; rng = np.random.default_rng(20261118)
H = MT / "human-scores"
lab = {"MQM": read_seg(H / f"{LP}.mqm.seg.score"), "Crowd DA": read_seg(H / f"{LP}.wmt.seg.score"),
       "Source-based DA": read_seg(H / f"{LP}.wmt-appraise.seg.score")}
mets = {m: read_seg(p) for m, p in metric_files(MT / "metric-scores" / LP).items()}
systems = sorted(s for s in set.intersection(*[set(v) for v in lab.values()])
                 if not s.startswith("ref") and all(s in d for d in mets.values()))
nseg = len(lab["MQM"][systems[0]])
L = {k: np.vstack([v[s] for s in systems]) for k, v in lab.items()}          # systems x segments
M = {m: np.vstack([d[s] for s in systems]) for m, d in mets.items()}
M = {m: v for m, v in M.items() if np.isfinite(v).mean() > 0.9}
names = sorted(M)

def vec(h, cols):
    out = []
    for m in names:
        a, b = h[:, cols].ravel(), M[m][:, cols].ravel(); ok = np.isfinite(a) & np.isfinite(b)
        out.append(spearmanr(a[ok], b[ok])[0])
    return np.array(out)

ref = vec(L["MQM"], np.arange(nseg))
st = json.loads((ROOT / "results" / "proposal_stats.json").read_text()); tstar = st.get("PilotTauStarZhTwentyTwo")
rows = []
for k in ("Crowd DA", "Source-based DA"):
    avail = np.where(np.isfinite(L[k]).any(axis=0))[0]
    budgets = [b for b in (25, 50, 100, 200, 400, 800, 1600) if b < len(avail)] + [len(avail)]
    for b in budgets:
        reps = 1 if b == len(avail) else NREP
        ts = [kendalltau(vec(L[k], rng.choice(avail, b, replace=False)), ref)[0] for _ in range(reps)]
        items = int(np.isfinite(L[k][:, avail]).sum() * b / len(avail))
        rows.append(dict(source=k, budget_src=b, approx_items=items, tau_mean=float(np.mean(ts)),
                         tau_lo=float(np.quantile(ts, .025)), tau_hi=float(np.quantile(ts, .975))))
        print(rows[-1], flush=True)

with open(ROOT / "results" / "pilot_exchange_rate.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

fig, ax = plt.subplots(figsize=(3.3, 2.3))
col = {"Crowd DA": "#eb6834", "Source-based DA": "#2a78d6"}
for k in col:
    r = [x for x in rows if x["source"] == k]
    x = [q["approx_items"] for q in r]
    ax.plot(x, [q["tau_mean"] for q in r], marker="o", ms=3, color=col[k], label=k)
    ax.fill_between(x, [q["tau_lo"] for q in r], [q["tau_hi"] for q in r], color=col[k], alpha=.15, lw=0)
if tstar is not None:
    ax.axhline(tstar, color="0.3", ls="--", lw=1); ax.text(ax.get_xlim()[0] if False else min(q["approx_items"] for q in rows), tstar, " MQM split-half", va="bottom", fontsize=7, color="0.3")
ax.set_xscale("log"); ax.set_xlabel("Labelled outputs (log scale)", fontsize=8)
ax.set_ylabel("Kendall $\\tau$ with MQM\nmetric ranking", fontsize=8); ax.tick_params(labelsize=7)
ax.legend(fontsize=7, frameon=False, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); out = ROOT / "proposal" / "figs" / "exchange_pilot.pdf"; fig.savefig(out)

full = {k: [x for x in rows if x["source"] == k][-1] for k in col}
new = {"PilotXrNMetrics": len(names), "PilotXrNSystems": len(systems), "PilotXrNReps": NREP,
       "PilotXrCrowdFullTau": round(full["Crowd DA"]["tau_mean"], 2),
       "PilotXrSrcFullTau": round(full["Source-based DA"]["tau_mean"], 2),
       "PilotXrCrowdFullItems": full["Crowd DA"]["approx_items"],
       "PilotXrSrcFullItems": full["Source-based DA"]["approx_items"]}
if tstar is not None:
    for k, key in (("Crowd DA", "Crowd"), ("Source-based DA", "Src")):
        hit = [x["approx_items"] for x in rows if x["source"] == k and x["tau_mean"] >= tstar]
        new[f"PilotXr{key}ReachesTarget"] = "yes" if hit else "no"
        if hit: new[f"PilotXr{key}ItemsAtTarget"] = min(hit)
        else: st.pop(f"PilotXr{key}ItemsAtTarget", None)
st.update(new); (ROOT / "results" / "proposal_stats.json").write_text(json.dumps(st, indent=1, ensure_ascii=False, sort_keys=True))
print(new)
