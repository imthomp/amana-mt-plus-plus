from pathlib import Path

from amanamt.daparse import anon, campaign_of, row


def test_anon_is_salted_per_campaign_and_hides_the_id():
    a = anon(2018, "main", "someone@example.com")
    assert a == anon(2018, "main", "someone@example.com") and len(a) == 12
    assert a != anon(2019, "main", "someone@example.com") and "someone" not in a


def test_campaign_rules_and_row_pool():
    p19 = Path("x/newstest2019-humaneval/turkle-sntlevel-humaneval-newstest2019/analysis/ad-good-raw.csv")
    assert campaign_of(2019, p19) == ("turkle-sntlevel", "sys", "researcher", 1)
    p17 = Path("x/anon-proc-hits-sys-combined/analysis/ad-good-raw.csv.gz")
    assert campaign_of(2017, p17)[3] == 0                     # the combined view is not primary
    rec = dict(HITId="NA", WorkerId="w", sid="5", sys_id="s", type="SYSTEM", score="70", time="1")
    r = row(2018, Path("x/newstest2018-humaneval/analysis/ad-good-raw.csv"), "ad", "cs-en", rec)
    assert r["pool"] == "researcher" and r["protocol"] == "da-adequacy" and r["annotator"] != "w"
    assert row(2018, Path("x/a.csv"), "ad", "cs-en", rec | {"HITId": "3AB"})["pool"] == "crowd-mturk"
