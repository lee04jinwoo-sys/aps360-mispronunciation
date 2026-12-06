"""Augmentation and DH/TH analysis (results/augment_dhth_protocol.md).

Rebuilds test scores of cnn_pt, cnn_aug and cnn_dhth from checkpoints, checks
them against each run's saved test F1, and writes results/augment_dhth.json.
Usage: python -m src.run_dhth [data/cache]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src import build_cache, cnn, dataset, metrics
from src.run_ablation import SEEDS, compare
from src.run_cnn import phone_subset

ALWAYS_POSITIVE = lambda r: 2 * r / (1 + r)  # noqa: E731


def _scores(test, cache, tag, norm):
    out = []
    for seed in SEEDS:
        saved = json.loads(Path(f"results/{tag}_seed{seed}.json").read_text())
        net = cnn.PhoneCNN()
        net.load_state_dict(torch.load(cache / f"{tag}_seed{seed}.pt", map_location="cpu"))
        s = cnn.predict_scores(net, norm, test)
        f1 = metrics.prf(test["label"], (s >= saved["threshold_from_val"]).astype(int))["f1"]
        gap = abs(f1 - saved["test_overall"]["f1"])
        assert gap < 2e-3, f"{tag} seed {seed} not reproduced (F1 differs by {gap:.4f})"
        out.append((s, saved["threshold_from_val"]))
    return out


def phone_report(y, runs, mask) -> dict:
    yy = y[mask]
    per_seed_auc = [metrics.auc(yy, s[mask]) for s, _ in runs]
    mean_score = np.mean([s[mask] for s, _ in runs], axis=0)
    lo, hi = metrics.bootstrap_auc_ci(yy, mean_score, n=1000, seed=0)
    f1 = [metrics.prf(yy, (s[mask] >= t).astype(int))["f1"] for s, t in runs]
    rate = float(yy.mean())
    return {
        "n": int(mask.sum()), "error_rate": rate,
        "auc_per_seed": per_seed_auc, "auc_seed_mean_score": metrics.auc(yy, mean_score),
        "auc_ci95": [lo, hi], "learns_from_audio": bool(lo > 0.5),
        "f1_mean": float(np.mean(f1)), "always_positive_f1": ALWAYS_POSITIVE(rate),
    }


def main(cache: Path) -> dict:
    test = build_cache.load_arrays(cache / "test.npz")
    with np.load(cache / "pretrain_norm.npz") as f:
        norm = cnn.Normalizer(f["mean"], f["std"])
    y = test["label"]
    korean = test["speaker"] == "YKWK"

    full = {tag: _scores(test, cache, tag, norm) for tag in ("cnn_pt", "cnn_aug")}
    f1 = {k: [metrics.prf(y, (s >= t).astype(int))["f1"] for s, t in v] for k, v in full.items()}
    f1_kr = {k: [metrics.prf(y[korean], (s[korean] >= t).astype(int))["f1"] for s, t in v]
             for k, v in full.items()}

    sub = phone_subset(test)
    spec = _scores(sub, cache, "cnn_dhth", norm)

    phones = {}
    for ph in ("DH", "TH"):
        idx = dataset.PHONE_INDEX[ph]
        m_full, m_sub = test["phone"] == idx, sub["phone"] == idx
        phones[ph] = {
            "cnn_pt": phone_report(y, full["cnn_pt"], m_full),
            "cnn_aug": phone_report(y, full["cnn_aug"], m_full),
            "cnn_dhth": phone_report(sub["label"], spec, m_sub),
        }

    a = compare(f1["cnn_pt"], f1["cnn_aug"])
    result = {
        "experiment_A_test_f1": {
            "pretrained_mean": a["scratch_mean"], "pretrained_sd": a["scratch_sd"],
            "augmented_mean": a["pretrained_mean"], "augmented_sd": a["pretrained_sd"],
            "mean_diff": a["mean_diff"], "paired_diffs": a["paired_diffs"], "paired_wins": a["paired_wins"],
            "augmentation_helps": a["pretraining_helps"],
        },
        "per_seed_test_f1": f1,
        "korean_f1": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1))} for k, v in f1_kr.items()},
        "augmented_precision_recall_mean": {
            k: float(np.mean([metrics.prf(y, (s >= t).astype(int))[k] for s, t in full["cnn_aug"]]))
            for k in ("precision", "recall")},
        "experiment_B_dh_th": phones,
        "reproduction_check": "all runs rebuilt from checkpoints, within 2e-3 of saved test F1",
    }
    Path("results/augment_dhth.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/cache")), indent=2))
