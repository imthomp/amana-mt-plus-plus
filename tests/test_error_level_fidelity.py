import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "error_level_fidelity", Path(__file__).resolve().parents[1] / "scripts" / "error_level_fidelity.py")
ef = importlib.util.module_from_spec(spec); sys.modules["error_level_fidelity"] = ef; spec.loader.exec_module(ef)


def test_esa_spans_end_inclusive_and_omissions():
    raw = '[{"start_i":2,"end_i":4,"severity":"minor"},{"start_i":"missing","end_i":"missing","severity":"major"}]'
    spans, omit = ef.esa_spans(raw)
    assert spans == [(2, 5, "minor"), (None, None, "major")] and omit == 1
    assert ef.span_score(spans) == -6.0


def test_mqm_spans_target_side_critical_to_major():
    raw = ('{"errors": [{"start": 0, "end": 3, "severity": "critical", "is_source_error": false},'
           '{"start": 1, "end": 2, "severity": "minor", "is_source_error": true},'
           '{"start": 4, "end": 4, "severity": "minor", "is_source_error": false},'
           '{"start": 5, "end": 7, "severity": "neutral", "is_source_error": false}]}')
    assert ef.mqm_spans(raw) == [(0, 3, "major")]


def test_char_map_major_wins_and_skips_omissions():
    m = ef.char_map([(0, 3, "minor"), (2, 4, "major"), (None, None, "major")])
    assert m == {0: "minor", 1: "minor", 2: "major", 3: "major"}


def test_compare_identical_sources_is_perfect():
    X = {("a", 0): (90.0, [(0, 3, "minor")]), ("b", 0): (40.0, [(0, 5, "major")]),
         ("a", 1): (100.0, []), ("b", 1): (70.0, [(2, 4, "minor")])}
    G = {k: (ef.span_score(v[1]), v[1]) for k, v in X.items()}
    r = ef.compare(X, G, np.random.default_rng(0), 5)
    assert r["char_f1"] == 1.0 and r["sev_agree"] == 1.0 and r["agree_any"] == 1.0
    assert r["acc_spans"] == 1.0 and r["acc_holistic"] == 1.0


def test_load_prefill_parses_python_literal(tmp_path):
    import json
    b = [{"items": [{"itemType": "TGT", "_item": "sysA | 3 | doc", "mqm": "[{'start_i': 2, 'end_i': 4, 'severity': 'major'}]"},
                    {"itemType": "TGT", "_item": "sysA | 5 | doc", "mqm": [{"start_i": 0, "end_i": 0, "severity": "minor"}]},
                    {"itemType": "BAD", "_item": "sysA | 4 | doc", "mqm": "[]"}]}]
    (tmp_path / "b.json").write_text(json.dumps(b))
    assert ef.load_prefill(tmp_path, "b.json") == {("sysA", 3): (-5.0, [(2, 5, "major")]),
                                                   ("sysA", 5): (-1.0, [(0, 1, "minor")])}


def test_trim_drops_leading_space_and_bom_of_xcomet_spans():
    h = "﻿Polizei nach außerhalb des Hauses"
    assert ef.trim(h, 0, 8) == (1, 8)                       # BOM
    a, z = ef.trim(h, 13, 27)
    assert h[a:z] == "außerhalb des"


def test_run_pairs_ci_independent_of_other_pairs():
    # regression: one shared RNG made a row's CI shift whenever a pair was added before it (xCOMET-XXL, 12-10)
    X = {("a", 0): (90.0, [(0, 3, "minor")]), ("b", 0): (40.0, [(0, 5, "major")]),
         ("a", 1): (100.0, []), ("b", 1): (70.0, [(2, 4, "minor")]), ("a", 2): (60.0, [(1, 6, "major")]),
         ("b", 2): (80.0, [])}
    G = {k: (s - 5.0, sp[:1]) for k, (s, sp) in X.items()}
    H = {k: (s + 3.0, []) for k, (s, sp) in X.items()}
    src = {"x": X, "g": G, "h": H}
    alone = ef.run_pairs(src, [("x", "g")], 50)[0]
    after = ef.run_pairs(src, [("h", "g"), ("x", "h"), ("x", "g")], 50)[-1]
    assert alone == after
