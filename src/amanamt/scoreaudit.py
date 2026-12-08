"""Completeness audit for one metric's scores (mtscore.run output: meta-shard*.json + part-*.parquet).

A metric passes when: every shard meta exists and is complete; all metas name the same items file
SHA, equal to the SHA of the items table; the scored keys are exactly the item keys, each once; the
null scores are exactly the expected ones (reference-based: keys whose reference is missing; QE: none);
every non-null score is finite; and a neural metric ran on one GPU type (lexical metrics are exempt).
"""
import math

GPU_BY_HOST = (("cs-2-", "H100"), ("cs-1-", "A100"), ("dw-", "A100"), ("m13h-", "H200"), ("m9", "CPU"), ("m12-", "CPU"))   # m12: TER stage 3 (16170899)


def meta_files(d) -> list:
    """Shard metas of one metric dir: meta-shardXXXofYYY.json, or meta.json from an unsharded run (stage-1 runs
    before sharding; the first stage-1 audit with this script listed 12 complete metrics as in progress)."""
    from pathlib import Path
    d = Path(d)
    return sorted(d.glob("meta-*.json")) + ([d / "meta.json"] if (d / "meta.json").exists() else [])


def gpu_class(host: str) -> str:
    for prefix, cls in GPU_BY_HOST:
        if host.startswith(prefix):
            return cls
    return f"unknown:{host}"


def audit_metric(metas: list[dict], scores, items_keys: set, null_ref_keys: set, items_sha: str) -> dict:
    """metas: parsed shard metas; scores: DataFrame(key, score) over all parts."""
    problems = []
    m = metas[0]["metric"] if metas else {}
    nshards = metas[0].get("nshards") if metas else None
    shards = sorted(d.get("shard") for d in metas)
    if not metas or shards != list(range(nshards or 0)):
        problems.append(f"shard metas {shards} != 0..{(nshards or 0) - 1}")
    if not all(d.get("complete") for d in metas):
        problems.append("incomplete shards " + str([d.get("shard") for d in metas if not d.get("complete")]))
    shas = {d.get("items_sha256") for d in metas}
    if shas != {items_sha}:
        problems.append(f"items sha {sorted(map(str, shas))} != {items_sha}")
    gpus = sorted({gpu_class(d.get("host", "")) for d in metas})
    if m.get("backend") != "lexical" and len(gpus) != 1:
        problems.append(f"mixed GPU types {gpus}")
    keys = scores["key"]
    dup = int(keys.duplicated().sum())
    if dup:
        problems.append(f"{dup} duplicate keys")
    got = set(keys)
    missing, extra = len(items_keys - got), len(got - items_keys)
    if missing or extra:
        problems.append(f"keys: {missing} missing, {extra} not in items")
    nulls = set(scores.loc[scores["score"].isna(), "key"])
    expected = null_ref_keys if m.get("needs_ref") else set()
    if nulls != expected:
        problems.append(f"nulls: {len(nulls - expected)} unexpected, {len(expected - nulls)} expected but scored")
    vals = scores["score"].dropna().astype(float)
    nonfinite = int(sum(not math.isfinite(v) for v in vals))
    if nonfinite:
        problems.append(f"{nonfinite} non-finite scores")
    return {"metric": m.get("name"), "pass": not problems, "problems": problems, "n_keys": len(got),
            "n_null": len(nulls), "nshards": nshards, "gpu": gpus, "items_sha256": sorted(map(str, shas)),
            "score_min": float(vals.min()) if len(vals) else None,
            "score_max": float(vals.max()) if len(vals) else None}
