"""Hold-back guard (analysis_rules §1): no statistic involving WMT24, WMT25 or WMT26 human labels before the WMT24
final test. Every analysis reader of human scores calls check() first; coverage counts use masks and do not."""
HELD_OUT = ("wmt24", "wmt25", "wmt26")


class HeldOutError(RuntimeError):
    pass


def check(testset: str) -> str:
    if testset.lower().startswith(HELD_OUT):
        raise HeldOutError(f"{testset}: human labels are held out until the WMT24 final test (analysis_rules §1)")
    return testset
