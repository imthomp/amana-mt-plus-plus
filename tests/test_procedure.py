import numpy as np
import pytest

from amanamt.procedure import PairData, Theta, d1, taus


def make(rng, slices, S=6, N=60, M=8):
    mqm = rng.normal(size=(S, N))
    X = {f"m{k}": mqm + rng.normal(scale=0.3 + 0.3 * k, size=(S, N)) for k in range(M)}
    D = {n: mqm + rng.normal(scale=1.0, size=(S, N)) for n in ("BLEU", "chrF", "TER")}
    same = np.zeros((S, N), bool); same[:, :25] = True
    return PairData("t", "en-de", 2022, [f"s{i}" for i in range(S)], slices(mqm), mqm, X, D, same), sorted(X)


def test_single_slice_procedure_equals_stratification():
    rng = np.random.default_rng(0)
    pdat, ms = make(rng, lambda q: {"a": q + rng.normal(size=q.shape)})
    t, _, _ = taus(pdat, Theta(t1=0.99, t2=-1.0), ms)
    assert t["procedure"] == t["stratification"]


def test_labels_equal_to_mqm_give_tau_one():
    rng = np.random.default_rng(1)
    pdat, ms = make(rng, lambda q: {"a": q.copy()})
    t, _, _ = taus(pdat, Theta(), ms)
    assert t["procedure"] == t["stratification"] == pytest.approx(1.0) and t["pooled"] == pytest.approx(1.0)


def test_d1_flags_a_slice_that_scores_reference_identical_outputs_low_and_drops_it():
    rng = np.random.default_rng(2)
    def sl(q):
        good = q + rng.normal(scale=0.2, size=q.shape); good[:, :25] = q[:, :25] + 5    # identical-to-ref near top
        bad = rng.normal(size=q.shape); bad[:, :25] = -5                              # identical-to-ref at bottom
        return {"good": good, "bad": bad}
    pdat, ms = make(rng, sl)
    assert d1(pdat.slices["bad"], pdat.same) < 0.25 < 0.75 < d1(pdat.slices["good"], pdat.same)
    t, wts, _ = taus(pdat, Theta(t1=0.5), ms)
    assert wts == {"good": 1.0, "bad": 0.0}
    assert t["procedure"] >= t["stratification"]


def test_all_flagged_falls_back_to_equal_weights():
    rng = np.random.default_rng(3)
    pdat, ms = make(rng, lambda q: {"a": q.copy(), "b": q.copy()})
    _, wts, _ = taus(pdat, Theta(t1=1.01), ms)
    assert wts == {"a": 1.0, "b": 1.0}
