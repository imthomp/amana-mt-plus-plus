"""WMT10 metric scores number segments within each document; verification must map (doc, seg) to the
global line (it compared against the wrong sentences before, giving rho ~ 0 at every offset)."""
import importlib.util, sys, types
from pathlib import Path


def _doc_lines():
    src = Path(__file__).resolve().parents[1] / "scripts" / "textbuild.py"
    code = src.read_text()
    start = code.index("DOC = re.compile"); end = code.index("def judged_keys")
    ns = {"re": __import__("re")}
    exec(code[start:end], ns)
    return ns["doc_lines"]


def test_doc_relative_segments_map_to_global_lines(tmp_path):
    p = tmp_path / "s.xml"
    p.write_text('<doc docid="a" genre="nw"><seg id="1">x</seg><seg id="2">y</seg></doc>'
                 '<doc docid="b"><seg id="1">z</seg></doc>')
    dl = _doc_lines()(p)
    assert dl == {("a", "1"): 1, ("a", "2"): 2, ("b", "1"): 3}


def test_plain_text_has_no_doc_map(tmp_path):
    p = tmp_path / "s.txt"; p.write_text("x\ny\n")
    assert _doc_lines()(p) == {}
