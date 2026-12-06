"""WMT19-25 document domain (mtme documents/*.docs, first column) -> WMT26 judge-prompt domain.

Decided with Isaac 2026-12-05: map each document to the closest WMT26 domain (news, social, speech, edu)
and everything else to general. Checked by reading documents: "voice" is transcribed speech (cs-uk vlog,
uk voice messages); "manuals" are technical regulations/standards (general, not software); wmt22's
literal label "domain" is a placeholder some pairs use (cs-uk, uk-cs, uk-en, en-liv, liv-en, ru-sah,
sah-ru; mixed doc ids) -> general. "no-mqm" marks WMT21 documents without MQM, so its domain is the
test set's. Unknown labels raise, so a new mtme release cannot silently fall through to general.
"""

TESTSET_DEFAULT = {"wmt19": "news", "wmt20": "news", "wmt21.news": "news", "wmt21.tedtalks": "speech",
                   "wmt21.flores": "general"}
LABEL = {
    "newstest2019": "news", "newstest2020": "news", "newstest2021": "news", "news": "news",
    "social": "social",
    "speech": "speech", "voice": "speech", "tedtalks": "speech",
    "education": "edu", "edu": "edu",
    **{x: "general" for x in ("conversation", "domain", "ecommerce", "ec", "ad", "clipboard", "games", "manuals",
                              "official", "other", "personal", "qa", "user_review", "canary", "literary",
                              "dialogue")},
}


def judge_domain(testset: str, label: str) -> str:
    if label == "no-mqm":
        return TESTSET_DEFAULT[testset]
    return LABEL[label]
