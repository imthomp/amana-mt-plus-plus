"""Rules for joining WMT09-16 judgments to submitted metric scores (src/amanamt/early.py)."""
import numpy as np

from amanamt import early as _early
from amanamt.early import (
    ANCHOR,
    EXCLUDE,
    LOWER_BETTER,
    canonicalize_systems,
    is_ref,
    name_mapper,
    normalize_score,
    sysname,
    tau_like,
)

# Every metric name in results/metric_inventory.csv that contains ter/wer/per/cder/err (2026-12-02).
LOWER = ["BlockErrCats", "CharacTER", "CHARACTER", "EnXErrCats", "ITER", "TER", "TERp", "TERp_A",
         "WordBlockErrCats", "XEnErrCats", "wcd6p4er", "total-BS"]
HIGHER = ["TerrorCat", "depcheck", "mp4ibm1", "usaar-zwickel-cosine2meteor", "usaar-zwickel-cosine", "BS-like", "meteor-next-hter", "MTeRater", "MTeRater-Plus", "i_letter_BLEU",
          "i_letter_recall", "BLEU", "Meteor", "chrF", "posF", "AMBER", "SIMPBLEU"]

def test_lower_better_declared():
    assert [m for m in LOWER if not LOWER_BETTER.search(m)] == []

def test_lower_better_not_prefix():   # regression: "^TER" with re.I matched TerrorCat
    assert [m for m in HIGHER if LOWER_BETTER.search(m)] == []

def test_exclude_and_anchor():
    assert all(EXCLUDE.match(m) for m in ("Oracle", "random", "random2", "metric"))
    assert not any(EXCLUDE.match(m) for m in ("Meteor", "metricX", "BLEU"))
    assert ANCHOR.match("sentBLEU") and ANCHOR.match("chrF") and not ANCHOR.match("TER")

def test_name_mapper_submission_id():   # regression: online/rbmt systems dropped in rr_reliability
    m = name_mapper({"online-A.0", "rbmt1.0", "uedin.123"})
    assert m("online-A") == "online-A.0" and m("rbmt1") == "rbmt1.0"
    assert m("uedin.123") == "uedin.123" and m("UEDIN.123") == "uedin.123"
    assert m("nobody") is None

def test_name_mapper_ambiguous_base_unmapped():
    m = name_mapper({"uedin.1", "uedin.2"})
    assert m("uedin") is None and m("uedin.2") == "uedin.2"

def test_name_mapper_prefers_exact_case_base_before_casefold():
    m = name_mapper({"online-A.0", "online-a.0"})
    assert m("online-A") == "online-A.0"
    assert m("online-a") == "online-a.0"

def test_normalize_af_missing_marker_only():
    assert normalize_score("af", "-") == ""
    assert normalize_score("af", "5") == "5"
    assert normalize_score("rr", "-1") == "-1"
    assert normalize_score("edit", "-") == "-"

def test_sysname():
    assert sysname("newstest2013.cs-en.cu-zeman.2710") == "cu-zeman.2710"
    assert sysname("newstest2015.online-E.0.en-de.txt") == "online-E"
    assert sysname("newsdiscusstest2015.USAAR-gacha.3962.en-fr") == "USAAR-gacha.3962"

def test_is_ref():
    assert all(is_ref(s) for s in ("_ref", "REF", "reference", "Human"))
    assert not is_ref("LIMSI-CNRS-mosesSoulMoreFeatures.4000")

def test_tau_like_ties_discordant():
    D = np.array([[1, -1], [2, 0], [-1, 3]], float)   # pairs x metrics, better - worse
    np.testing.assert_allclose(tau_like(D, np.ones(3, bool)), [1 / 3, -1 / 3])
    np.testing.assert_allclose(tau_like(D, np.array([True, False, False])), [1, -1])

def test_testset():
    assert _early.testset(2015, "news", "news-discussion") == "newsdiscusstest2015"
    assert _early.testset(2013, "news", "") == "newstest2013"
    assert _early.testset(2011, "featured-haitian", "clean") == "HCsyscombtest2011.htclean"
    assert _early.testset(2011, "tunable-metrics", "") is None

def test_canonicalize_merges_case_variants_across_metrics():   # WMT16 DTED "online-a.0"
    mets = {"BEER": {("online-A.0", 1): .5}, "MPEDA": {("online-A.0", 1): .4}, "DTED": {("online-a.0", 1): .3}}
    out = canonicalize_systems(mets)
    assert out["DTED"] == {("online-A.0", 1): .3} and out["BEER"] == mets["BEER"]

def test_canonicalize_keeps_variants_one_metric_distinguishes():
    mets = {"X": {("sysA", 1): 1.0, ("SYSA", 1): 2.0}, "Y": {("sysA", 1): 1.0}}
    assert canonicalize_systems(mets) == mets

def test_wmt10_testset_and_segment_join(tmp_path):
    assert _early.testset(2010, "news", "") == "newssyscombtest2010"
    p = tmp_path / "wmt10_segmap.csv"
    p.write_text("lp,item,doc,seg\nde-en,39,lidovky.cz/2009/12/10/75519,6\n")
    m = _early.load_segmap(p)
    row = {"lp": "de-en", "doc": "lidovky.cz/2009/12/10/75519", "seg": "6"}
    assert _early.seg_of(2010, row, m) == 39
    assert _early.seg_of(2010, {**row, "seg": "7"}, m) is None   # never judged
    assert _early.seg_of(2013, {"lp": "de-en", "doc": "", "seg": "12"}, m) == 12

def test_annotator_hash_hides_raw_ids():
    h = _early.annotator_hash(2010, "A0FAKEWORKER01")
    assert len(h) == 12 and all(c in "0123456789abcdef" for c in h) and "A23KO2" not in h
    assert h == _early.annotator_hash(2010, "A0FAKEWORKER01") != _early.annotator_hash(2011, "A0FAKEWORKER01")
