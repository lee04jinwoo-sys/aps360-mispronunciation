"""Per-phone decision thresholds (results/phone_threshold_protocol.md)."""
import numpy as np

from src import metrics, phone_threshold as pt


def two_phone_data(n=2000, seed=0):
    """Phone 0 scores live around 0.2-0.4, phone 1 around 0.6-0.8: one global cut fits neither."""
    rng = np.random.default_rng(seed)
    phone = rng.integers(0, 2, n)
    y = rng.integers(0, 2, n)
    base = np.where(phone == 0, 0.2, 0.6)
    scores = base + 0.15 * y + rng.normal(0, 0.03, n)
    return y, scores, phone


def test_rare_phones_keep_the_global_threshold():
    y = np.array([1] * 10 + [0] * 10 + [1] * 30 + [0] * 30)
    phone = np.array([5] * 20 + [7] * 60)
    scores = np.linspace(0, 1, 80)
    th = pt.fit(y, scores, phone, global_t=0.5)
    assert th[5] == 0.5
    assert 7 in th


def test_validation_f1_never_drops_below_the_global_rule():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 3000)
    phone = rng.integers(0, 5, 3000)
    scores = rng.random(3000) * 0.5 + 0.3 * y
    t = metrics.best_threshold(y, scores)
    th = pt.fit(y, scores, phone, global_t=t)
    f_global = metrics.prf(y, (scores >= t).astype(int))["f1"]
    f_phone = metrics.prf(y, pt.predict(scores, phone, th, t))["f1"]
    assert f_phone >= f_global - 1e-12


def test_recovers_separate_cuts_when_phones_need_them():
    y, s, ph = two_phone_data()
    t = metrics.best_threshold(y, s)
    th = pt.fit(y, s, ph, global_t=t)
    yt, st, pht = two_phone_data(seed=1)
    f_global = metrics.prf(yt, (st >= t).astype(int))["f1"]
    f_phone = metrics.prf(yt, pt.predict(st, pht, th, t))["f1"]
    assert f_phone > 0.95 and f_phone > f_global + 0.15


def test_unseen_phone_uses_global_threshold():
    pred = pt.predict(np.array([0.4, 0.6]), np.array([9, 9]), {0: 0.1}, 0.5)
    assert pred.tolist() == [0, 1]


def test_fit_is_deterministic():
    y, s, ph = two_phone_data()
    assert pt.fit(y, s, ph, 0.5) == pt.fit(y, s, ph, 0.5)
