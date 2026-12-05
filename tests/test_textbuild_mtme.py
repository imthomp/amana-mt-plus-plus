"""Stage-2 text table helpers (scripts/textbuild_mtme.py, scripts/mtme_std_refs.py)."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_std_ref_parser_handles_metainfo_replace_and_named_dicts():
    m = _load("mtme_std_refs")
    text = (
        "import dataclasses\n"
        "W24 = MetaInfo('refA', {}, set(), set())\n"
        "PP_DATA = {'en-de_DE': dataclasses.replace(W24, std_ref='posteditB')}\n"
        "DATA = {'wmt24': {'en-de': dataclasses.replace(W24, std_ref='refB'), 'en-es': W24},\n"
        "        'wmt24pp': PP_DATA}\n")
    assert m.parse(text) == {"wmt24": {"en-de": "refB", "en-es": "refA"}, "wmt24pp": {"en-de_DE": "posteditB"}}


def test_split_lp_keeps_locale():
    import pytest
    pytest.importorskip("sacrebleu")
    m = _load("textbuild_mtme")
    assert m.split_lp("en-de") == ("en", "de", "de")
    assert m.split_lp("cs-de_DE") == ("cs", "de", "de_DE")


def test_key_matches_stage1_convention():
    import hashlib

    import pytest
    pytest.importorskip("sacrebleu")
    m = _load("textbuild_mtme")
    exp = hashlib.sha256("\x1f".join(("s", "h", "", "de")).encode()).hexdigest()[:16]
    assert m.key("s", "h", None, "de") == exp == m.key("s", "h", "", "de")


def test_offset_r_detects_shift():
    import pytest
    pytest.importorskip("sacrebleu")
    m = _load("textbuild_mtme")
    ours = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0, None]
    theirs = [1.1, 5.2, 2.1, 7.9, 3.2, 9.1, 4.0]
    assert m.offset_r(ours, theirs, 0) > 0.99
    assert m.offset_r(ours, theirs, 1) < 0.5
