"""Rules for joining WMT09-16 judgments to submitted metric scores (_early.py)."""
import numpy as np
import _early
from _early import LOWER_BETTER, EXCLUDE, ANCHOR, name_mapper, sysname, is_ref, tau_like

# Every metric name in results/metric_inventory.csv that contains ter/wer/per/cder/err (2026-12-02).
LOWER = ["BlockErrCats", "CharacTER", "CHARACTER", "EnXErrCats", "ITER", "TER", "TERp", "TERp_A",
         "WordBlockErrCats", "XEnErrCats", "wcd6p4er"]
HIGHER = ["TerrorCat", "meteor-next-hter", "MTeRater", "MTeRater-Plus", "i_letter_BLEU",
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
