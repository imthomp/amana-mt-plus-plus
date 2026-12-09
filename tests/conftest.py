import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SCRATCH = Path.home() / "nobackup/archive/amanamt_bench/scratch_pytest"


def pytest_configure(config):
    """On the cluster, keep pytest's tmp_path off /tmp (node-local; Isaac's rule). pytest clears basetemp at each
    run, so it is a dedicated directory. CI (no ~/nobackup) keeps the default."""
    if config.option.basetemp is None and SCRATCH.parent.is_dir():
        config.option.basetemp = str(SCRATCH)
