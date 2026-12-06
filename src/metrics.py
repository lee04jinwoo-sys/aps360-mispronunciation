"""Precision / recall / F1 on the *mispronounced* class, shared by all models."""
import numpy as np

from src.data_stats import L1


def prf(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def prf_by_l1(y_true: np.ndarray, y_pred: np.ndarray, speakers: np.ndarray) -> dict[str, dict[str, float]]:
    languages = np.array([L1[s] for s in speakers])
    return {
        lang: prf(y_true[languages == lang], y_pred[languages == lang])
        for lang in sorted(set(languages))
    }


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """The score threshold (predict 1 when score >= t) that maximises F1.

    Sorts once and sweeps with cumulative sums: O(N log N), tie-aware.
    """
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], y_true[order]
    tp = np.cumsum(y)
    predicted = np.arange(1, len(s) + 1)
    positives = int(y_true.sum())
    precision = tp / predicted
    recall = tp / positives if positives else np.zeros_like(precision, dtype=float)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    cut_here = np.append(s[1:] != s[:-1], True)  # only cut between distinct scores
    f1 = np.where(cut_here, f1, -1.0)
    return float(s[int(np.argmax(f1))])


def auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC via the rank-sum statistic; ties count one half."""
    from scipy.stats import rankdata

    y = np.asarray(y_true).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_auc_ci(y_true: np.ndarray, scores: np.ndarray, n: int = 1000, seed: int = 0,
                     level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the AUC, resampling instances with replacement."""
    rng = np.random.default_rng(seed)
    m = len(y_true)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, m, m)
        v = auc(y_true[idx], scores[idx])
        if not np.isnan(v):
            vals.append(v)
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
