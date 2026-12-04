"""Merge the WMT22 zh-en split-half tau* 95% range from results/pilot_tau_star.csv
(written by pilot_tau_star.py) into results/proposal_stats.json."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(ROOT / "results" / "pilot_tau_star.csv")))
r = [x for x in rows if (x["testset"], x["lp"]) == ("wmt22", "zh-en")]
assert len(r) == 1
p = ROOT / "results" / "proposal_stats.json"; st = json.loads(p.read_text())
st["PilotTauStarZhTwentyTwoLo"] = round(float(r[0]["tau_lo"]), 2)
st["PilotTauStarZhTwentyTwoHi"] = round(float(r[0]["tau_hi"]), 2)
assert round(float(r[0]["tau_mean"]), 2) == st["PilotTauStarZhTwentyTwo"]
p.write_text(json.dumps(st, indent=1, ensure_ascii=False, sort_keys=True))
print(st["PilotTauStarZhTwentyTwoLo"], st["PilotTauStarZhTwentyTwoHi"])
