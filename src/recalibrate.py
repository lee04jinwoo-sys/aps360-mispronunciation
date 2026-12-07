"""Threshold recalibration on new data with speaker-disjoint splits (results/recalibration_protocol.md)."""
import numpy as np

from src import metrics


def split_speakers(speaker: np.ndarray, is_child: dict, seed: int) -> tuple[list, list]:
    """(calibration pool in shuffled order, evaluation speakers); half of each age group, rounded down, in the pool."""
    rng = np.random.default_rng(seed)
    pool, ev = [], []
    for group in (True, False):
        spk = sorted(s for s in np.unique(speaker) if bool(is_child[s]) == group)
        spk = [spk[i] for i in rng.permutation(len(spk))]
        k = len(spk) // 2
        pool += spk[:k]
        ev += spk[k:]
    pool = [pool[i] for i in rng.permutation(len(pool))]
    return pool, sorted(ev)


def _prf_at(y, s, t):
    return metrics.prf(y, (s >= t).astype(int))


def evaluate_split(y: np.ndarray, s: np.ndarray, speaker: np.ndarray, is_child: dict,
                   original_t: float, seed: int, cal_sizes=(5, 10, None)) -> dict:
    pool, ev = split_speakers(speaker, is_child, seed)
    em = np.isin(speaker, ev)
    ye, se = y[em], s[em]
    out = {"n_eval_speakers": len(ev), "original": _prf_at(ye, se, original_t), "recalibrated": {}}
    for k in cal_sizes:
        cm = np.isin(speaker, pool if k is None else pool[:k])
        t = metrics.best_threshold(y[cm], s[cm])
        out["recalibrated"]["all" if k is None else str(k)] = {**_prf_at(ye, se, t), "threshold": t}
    t_or = metrics.best_threshold(ye, se)
    out["oracle"] = {**_prf_at(ye, se, t_or), "threshold": t_or}
    rate = float(ye.mean())
    out["always_mispronounced_f1"] = 2 * rate / (1 + rate)
    return out


def gap_closed(original: float, recalibrated: float, oracle: float) -> float:
    gap = oracle - original
    return float((recalibrated - original) / gap) if gap > 0 else 0.0
