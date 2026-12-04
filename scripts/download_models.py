"""Download the AmanaMT++ fixed-set checkpoints that are not yet in the HF cache (login node; ORC
rules allow downloads there without the proxy). Records each repo's resolved commit hash so every
score can be traced to exact weights. Skips TF/Flax duplicates of PyTorch weights; for google/mt5-xl
only the tokenizer is fetched (MetricX uses it; weights come from the MetricX repos).
Writes results/model_manifest.json (merged, never blind-overwritten).
Usage: python -I download_models.py
"""
import json
import sys
import time
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = {   # repo -> allow_patterns (None = all minus ignore)
    "google/gemma-4-12B-it": None,
    "google/gemma-4-31B-it": None,
    "Qwen/Qwen3.6-35B-A3B": None,
    "google/metricx-23-xl-v2p0": None,
    "google/metricx-23-qe-xl-v2p0": None,
    "lucadiliello/BLEURT-20": None,
    "Unbabel/wmt20-comet-da": None,
    "Unbabel/wmt20-comet-qe-da": None,
    "Unbabel/wmt22-unite-da": None,
    "google/mt5-xl": ["*.json", "spiece.model", "*.txt"],
}
IGNORE = ["*.h5", "*.msgpack", "*.gguf", "*.onnx", "original/*"]

out = ROOT / "results" / "model_manifest.json"
man = json.loads(out.read_text()) if out.exists() else {}
for repo, allow in MODELS.items():
    t0 = time.time()
    try:
        # download by branch, then record the commit: a revision-pinned download writes no refs/main,
        # so offline loading by name fails on compute nodes (gate job 15988904)
        path = snapshot_download(repo, allow_patterns=allow, ignore_patterns=None if allow else IGNORE, max_workers=4)
        sha = Path(path).name
        size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
        man[repo] = {"revision": sha, "bytes": size, "allow_patterns": allow,
                     "downloaded": time.strftime("%Y-%m-%d")}
        print(f"OK {repo} {sha[:10]} {size / 1e9:.1f} GB {time.time() - t0:.0f}s", flush=True)
    except Exception as e:   # keep going; report at the end
        man.setdefault(repo, {})["error"] = f"{type(e).__name__}: {e}"[:300]
        print(f"FAIL {repo}: {type(e).__name__}: {e}", flush=True)
    tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(man, indent=1, sort_keys=True)); tmp.replace(out)
sys.exit(1 if any("error" in v for v in man.values()) else 0)
