import pandas as pd

from amanamt.scoreaudit import audit_metric, gpu_class


def _meta(shard, host="dw-1-1", backend="comet", needs_ref=True, complete=True, sha="S", n=2):
    return {"metric": {"name": "M", "backend": backend, "needs_ref": needs_ref}, "shard": shard, "nshards": n,
            "complete": complete, "items_sha256": sha, "host": host}


def _scores(rows):
    return pd.DataFrame({"key": [k for k, _ in rows], "score": pd.array([s for _, s in rows], dtype="Float64")})


KEYS = {"a", "b", "c"}


def test_pass_with_expected_reference_nulls():
    r = audit_metric([_meta(0), _meta(1, host="cs-1-3")], _scores([("a", 1.0), ("b", 2.0), ("c", None)]),
                     KEYS, {"c"}, "S")
    assert r["pass"], r["problems"]
    assert r["gpu"] == ["A100"]       # cs-1-* and dw-* are the same A100-SXM4-80GB


def test_qe_metric_must_have_no_nulls():
    r = audit_metric([_meta(0, needs_ref=False), _meta(1, needs_ref=False)],
                     _scores([("a", 1.0), ("b", 2.0), ("c", None)]), KEYS, {"c"}, "S")
    assert not r["pass"] and any("nulls" in p for p in r["problems"])


def test_catches_mixed_gpu_duplicates_missing_and_wrong_sha():
    r = audit_metric([_meta(0, host="cs-2-1"), _meta(1, sha="T")], _scores([("a", 1.0), ("a", 1.0), ("c", None)]),
                     KEYS, {"c"}, "S")
    text = " ".join(r["problems"])
    for want in ("mixed GPU", "duplicate", "missing", "items sha"):
        assert want in text


def test_lexical_metrics_may_mix_cpu_and_gpu_hosts():
    # TER ran partly on dw GPU nodes, partly rerun on m9 CPU (16106246); the score does not depend on hardware.
    r = audit_metric([_meta(0, backend="lexical"), _meta(1, backend="lexical", host="m9-64-3")],
                     _scores([("a", 1.0), ("b", 2.0), ("c", None)]), KEYS, {"c"}, "S")
    assert r["pass"], r["problems"]
    assert gpu_class("m9-64-3") == "CPU" and gpu_class("cs-2-2") == "H100"
    assert gpu_class("m12-1-22") == "CPU"   # m12 CPU nodes were reported as unknown (stage-3 audit, 2026-12-08)


def test_incomplete_or_missing_shard_fails():
    r = audit_metric([_meta(0, complete=False)], _scores([("a", 1.0), ("b", 2.0), ("c", None)]), KEYS, {"c"}, "S")
    assert not r["pass"]


def test_meta_files_accepts_unsharded_meta(tmp_path):
    # Unsharded stage-1 runs wrote meta.json; the audit listed 12 complete metrics as in progress (2026-12-07).
    from amanamt.scoreaudit import meta_files
    (tmp_path / "meta.json").write_text("{}")
    assert meta_files(tmp_path) == [tmp_path / "meta.json"]
    (tmp_path / "meta-shard000of002.json").write_text("{}")
    assert len(meta_files(tmp_path)) == 2
