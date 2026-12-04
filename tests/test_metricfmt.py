"""Metric-score file selection and line parsing (src/amanamt/metricfmt.py)."""
from amanamt.metricfmt import EXCL, NAME, lp_norm, parse_lines, priority


def test_rank_named_metrics_not_excluded():   # regression: bare "rank" dropped 17 metric files
    for rel in ("WMT10AutomaticMetricScoresRelease110325/x/metricScores/complete/German-English-SVM_rank-seg.scr",
                "WMT10AutomaticMetricScoresRelease110325/x/metricScores/complete/English-Czech-meteor-next-rank-seg.scr",
                "wmt11-automatic-evaluation/automatic-evaluation/meteor/meteor-1.3-rank.seg"):
        assert NAME.search(rel.rsplit("/", 1)[1]) and not EXCL.search(rel), rel

def test_non_metric_files_excluded():
    for rel in ("WMT10/x/humanRanked/German-English-BLEU-seg.scr", "wmt12/submissions/segment-level-rankings/a.seg",
                "wmt12/submissions/system-level-rankings/a", "wmt14/results/out/x.seg", "wmt13/seg.tau",
                "wmt15/correlations/seg.txt", "wmt16/hybrid/seg", "wmt17/system-outputs/a.seg"):
        assert EXCL.search(rel), rel

def test_lp_norm():
    assert lp_norm("German-English") == "de-en" and lp_norm("cz-en") == "cs-en"
    assert lp_norm("htclean-en") == "ht-en" and lp_norm("HTRAW-en") == "ht-en"
    assert lp_norm("cs-en-x") is None and lp_norm("all") is None and lp_norm("en-12") is None

def test_parse_std_with_header_and_nan():
    lines = ["METRIC\tLP\tTESTSET\tSYSTEM\tSEG\tSCORE\n", "BLEU\tcs-en\tnewstest2013\tuedin.1\t3\t0.25\textra\n",
             "BLEU\tcs-en\tnewstest2013\tuedin.1\t4\tnan\n"]
    assert list(parse_lines(lines, 2013, "BLEU.seg.score")) == [
        ("BLEU", "cs-en", "newstest2013", "uedin.1", "", "3", "0.25"),
        ("BLEU", "cs-en", "newstest2013", "uedin.1", "", "4", "")]

def test_parse_wmt11_haitian_variant_kept_in_testset():
    out = list(parse_lines(["m\thtclean-en\tHCsyscombtest2011\tsysA\t1\t0.5\n"], 2011, "m.seg.score"))
    assert out == [("m", "ht-en", "HCsyscombtest2011.htclean", "sysA", "", "1", "0.5")]

def test_parse_wmt19_doc_format():
    out = list(parse_lines(["chrF\tde-en\tnewstest2019\tdoc7\tsysB\t12\t0.61\tref\tyes\n"], 2019, "x.seg.score.gz"))
    assert out == [("chrF", "de-en", "newstest2019", "sysB", "doc7", "12", "0.61")]

def test_parse_wmt10_name_format():
    out = list(parse_lines(["newssyscombtest2010 sysC 5 2 0.3\n", "header line\n"], 2010,
                           "German-English-SVM_rank-seg.scr"))
    assert out == [("SVM_rank", "de-en", "newssyscombtest2010", "sysC", "5", "2", "0.3")]

def test_priority_order():
    assert priority("x/final-metric-scores/a") > priority("x/submissions-processed/a") \
        > priority("x/other/a") > priority("x/as-received/a")
