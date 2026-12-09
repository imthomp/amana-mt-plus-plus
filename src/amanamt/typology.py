"""AmanaMT's language groupings, copied verbatim from the v2 code so RQ1 retests AmanaMT's findings on its own
definitions (amana-mt repo, commit ccd34fe, src/mqmbench/analysis/correlation.py: RESOURCE_TIERS,
MORPHOLOGY_TYPES). Languages v1 never saw are "unmapped", never guessed.
Key language of a pair: the non-English side (en-X -> X, X-en -> X); for pairs without English, the target
(v1 keyed morphology by target language).
"""
RESOURCE_TIERS = {
    "high":   ["de", "zh", "ru", "he"],
    "medium": ["es", "cs", "tr", "uk", "fr", "pl", "fi", "et", "is", "lt", "lv",
               "bn", "hi", "gu", "ta", "ja", "kk", "xh", "zu"],
    "low":    ["ha", "km", "ps", "sw", "ht", "lo", "th", "my", "am", "ka"],
}
MORPHOLOGY_TYPES = {
    "isolating":    ["zh", "th", "lo", "km", "my"],
    "agglutinative": ["tr", "fi", "et", "ka", "kk", "sw", "am", "ja", "ta"],
    "fusional":     ["de", "ru", "es", "cs", "fr", "pl", "uk", "is", "lt", "lv",
                     "he", "ps", "bn", "hi", "gu", "xh", "zu", "ha", "ht"],
}


def direction(lp: str) -> str:
    s, t = lp.split("-")
    return "en-X" if s == "en" else "X-en" if t == "en" else "X-Y"


def key_language(lp: str) -> str:
    s, t = lp.split("-")
    return t if s == "en" or t != "en" else s


def _lookup(table: dict, lang: str) -> str:
    return next((k for k, v in table.items() if lang in v), "unmapped")


def tier(lp: str) -> str:
    return _lookup(RESOURCE_TIERS, key_language(lp))


def morphology(lp: str) -> str:
    return _lookup(MORPHOLOGY_TYPES, key_language(lp))
