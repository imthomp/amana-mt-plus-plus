import pytest

from amanamt.judgedomain import judge_domain

# Every label in mtme v2 documents/*.docs for wmt19-25, listed 2026-12-05.
SEEN = {"wmt19": ["newstest2019"], "wmt20": ["newstest2020"], "wmt21.news": ["newstest2021", "no-mqm"],
        "wmt21.tedtalks": ["no-mqm", "tedtalks"], "wmt21.flores": ["no-mqm"],
        "wmt22": ["conversation", "domain", "ecommerce", "news", "social"],
        "wmt23": ["ad", "clipboard", "ec", "games", "manuals", "news", "official", "other", "personal", "qa", "social",
                  "speech", "user_review", "voice"],
        "wmt23.sent": ["news", "social", "speech", "user_review"],
        "wmt24": ["canary", "education", "literary", "news", "official", "personal", "social", "speech", "voice"],
        "wmt25": ["dialogue", "edu", "literary", "news", "social", "speech"]}


def test_every_seen_label_maps_to_a_wmt26_domain():
    for ts, labels in SEEN.items():
        for lab in labels:
            assert judge_domain(ts, lab) in {"news", "social", "speech", "edu", "general"}, (ts, lab)


def test_decided_cases():
    assert judge_domain("wmt21.news", "no-mqm") == "news"
    assert judge_domain("wmt21.tedtalks", "no-mqm") == "speech"
    assert judge_domain("wmt21.flores", "no-mqm") == "general"
    assert judge_domain("wmt24", "voice") == "speech"
    assert judge_domain("wmt23", "manuals") == "general"
    assert judge_domain("wmt22", "domain") == "general"    # placeholder label, not a domain


def test_unknown_label_raises():
    with pytest.raises(KeyError):
        judge_domain("wmt26", "legal")
