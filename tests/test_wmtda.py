"""WMT19 DA item/system conventions (src/amanamt/wmtda.py), as verified against mt-metrics-eval."""
from amanamt.wmtda import LineMapper, norm_system


def test_line_mapper(tmp_path):
    (tmp_path / "documents").mkdir()
    (tmp_path / "documents" / "de-en.docs").write_text("de-en\tdA\nde-en\tdA\nde-en\tdB\nde-en\tdA\n")
    m = LineMapper(tmp_path)
    assert [m("de-en", "appraise-doclevel", i) for i in ("dA_0", "dA_1", "dA_2", "dB_0", "dB_1")] == [1, 2, 4, 3, None]
    assert m("de-en", "turkle", "0") == 1 and m("de-en", "mturk-sentlevel", "5") == 5

def test_norm_system():
    assert norm_system("UEDIN.de-en", "de-en") == "UEDIN" and norm_system("UEDIN", "de-en") == "UEDIN"
