from amanamt.typology import direction, key_language, morphology, tier


def test_direction_and_key_language():
    assert direction("en-de") == "en-X" and direction("zh-en") == "X-en" and direction("de-fr") == "X-Y"
    assert key_language("en-de") == "de" and key_language("zh-en") == "zh" and key_language("bn-hi") == "hi"


def test_tiers_and_morphology_follow_v1_and_never_guess():
    assert tier("en-de") == "high" and tier("km-en") == "low" and tier("en-ja") == "medium"
    assert morphology("zh-en") == "isolating" and morphology("en-ja") == "agglutinative"
    assert tier("en-liv") == "unmapped" and morphology("en-iu") == "unmapped"
