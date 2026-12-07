"""Per-phone decision thresholds chosen on validation data (results/phone_threshold_protocol.md).

Coordinate ascent on overall F1: each eligible phone's threshold is moved to the
candidate that maximizes F1 over all phones with the others held fixed.
"""
import numpy as np

MIN_POS = MIN_NEG = 20
QUANTILES = np.linspace(0, 1, 41)
PASSES = 3


def _counts(y, s, t):
    pred = s >= t
    return np.array([int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())])


def _f1(c):  # c = (tp, fp, fn)
    denom = 2 * c[0] + c[1] + c[2]
    return 2 * c[0] / denom if denom else 0.0


def fit(y: np.ndarray, scores: np.ndarray, phone: np.ndarray, global_t: float,
        min_pos: int = MIN_POS, min_neg: int = MIN_NEG, passes: int = PASSES) -> dict[int, float]:
    """Threshold per phone id; phones without enough validation data keep `global_t`."""
    th, cands, counts = {}, {}, {}
    fixed = np.zeros(3, dtype=np.int64)
    for p in np.unique(phone):
        m = phone == p
        yp, sp = y[m], scores[m]
        if int(yp.sum()) < min_pos or int((1 - yp).sum()) < min_neg:
            th[int(p)] = global_t
            fixed += _counts(yp, sp, global_t)
            continue
        c = np.unique(np.concatenate([[global_t], np.quantile(sp, QUANTILES)]))
        cands[int(p)] = c
        counts[int(p)] = np.array([_counts(yp, sp, t) for t in c])
        th[int(p)] = global_t
    choice = {p: int(np.flatnonzero(cands[p] == global_t)[0]) for p in cands}
    for _ in range(passes):
        for p in sorted(cands):
            rest = fixed + sum(counts[q][choice[q]] for q in cands if q != p)
            f = np.array([_f1(rest + c) for c in counts[p]])
            best = int(np.argmax(f))
            if f[best] > f[choice[p]]:
                choice[p] = best
    for p in cands:
        th[p] = float(cands[p][choice[p]])
    return th


def predict(scores: np.ndarray, phone: np.ndarray, th: dict[int, float], global_t: float) -> np.ndarray:
    t = np.array([th.get(int(p), global_t) for p in phone])
    return (scores >= t).astype(int)
