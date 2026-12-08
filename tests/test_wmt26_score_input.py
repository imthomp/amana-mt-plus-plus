import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from wmt26_score_input import build  # noqa: E402


def _tables(rows):
    o = pd.DataFrame(rows, columns=["key", "collection", "ref_type"])
    t = pd.DataFrame({"key": sorted(set(o.key)), "src": "s", "hyp": "h", "ref": "r", "src_lang": "eng_Latn",
                      "tgt_lang": "deu_Latn"})
    return t, o


def test_keeps_only_human_refs_and_official_keys():
    t, o = _tables([("a", "official", "native"), ("b", "official", "pseudo"), ("c", "challenge", "unknown"),
                    ("d", "official", "postedit"), ("d", "official", "postedit"), ("e", "official", "none")])
    x = build(t, o).set_index("key")
    assert sorted(x.index) == ["a", "b", "d", "e"]
    assert x.ref.notna().to_dict() == {"a": True, "b": False, "d": True, "e": False}


def test_mixed_reference_types_raise():
    t, o = _tables([("a", "official", "native"), ("a", "official", "pseudo")])
    with pytest.raises(ValueError):
        build(t, o)
