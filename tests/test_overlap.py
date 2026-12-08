import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from amanamt.overlap import metrics, status  # noqa: E402

# The 31 Layer B metrics (mtscore registry names, metric_plan.md).
LAYER_B = ("BLEU chrF chrF++ TER BERTScore BLEURT-20 COMET-20 COMET-20-QE COMET-22 UniTE CometKiwi-22 CometKiwi-23-XL "
           "CometKiwi-23-XXL xCOMET-XL xCOMET-XL-QE xCOMET-XXL xCOMET-XXL-QE MetricX-23-XL MetricX-23-QE-XL "
           "MetricX-24-L MetricX-24-L-QE MetricX-24-XL MetricX-24-XL-QE MetricX-24-XXL MetricX-24-XXL-QE "
           "Gemma-4-31B Gemma-4-31B-QE Gemma-4-12B Gemma-4-12B-QE Qwen3.6-35B-A3B Qwen3.6-35B-A3B-QE").split()


def test_every_layer_b_metric_has_an_entry():
    assert len(LAYER_B) == 31
    assert set(LAYER_B) == metrics()


def test_documented_cases():
    assert status("BLEU", 2019, "de-en") == "no"
    assert status("COMET-20", 2019, "de-en") == "yes"
    assert status("COMET-20", 2020, "de-en") == "no"
    assert status("COMET-22", 2020, "en-de") == "yes"
    assert status("COMET-22", 2021, "en-de") == "no"
    assert status("BLEURT-20", 2015, "cs-en") == "yes"
    assert status("BLEURT-20", 2020, "cs-en") == "no"
    # MetricX-24: DA 2015-22 except into-English 2021-22 and en-zh 2022.
    assert status("MetricX-24-XXL", 2022, "en-de") == "yes"
    assert status("MetricX-24-XXL", 2022, "de-en") == "no"
    assert status("MetricX-24-XXL", 2021, "zh-en") == "yes"      # MQM 2021 zh-en
    assert status("MetricX-24-XXL", 2021, "ja-en") == "no"
    assert status("MetricX-24-XXL", 2021, "en-zh") == "yes"
    assert status("MetricX-24-XXL", 2022, "en-zh") == "no"
    assert status("MetricX-24-XXL", 2020, "de-en") == "yes"
    # MetricX-23 v2p0: WMT21 out-of-English DA undisclosed.
    assert status("MetricX-23-XL", 2021, "en-de") == "yes"         # MQM 2021
    assert status("MetricX-23-XL", 2021, "en-ja") == "unknown"
    assert status("MetricX-23-XL", 2021, "ja-en") == "no"
    assert status("xCOMET-XL", 2022, "en-de") == "unknown"
    assert status("xCOMET-XL", 2022, "en-ja") == "no"
    assert status("CometKiwi-23-XL", 2022, "zh-en") == "unknown"
    assert status("Gemma-4-31B", 2024, "en-es") == "unknown"
    assert status("UniTE", 2024, "en-es") == "no"
