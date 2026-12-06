"""Qualitative test examples for the final report, chosen by a fixed rule.

Speaker: YKWK (the Korean test speaker). Model: cnn_aug, score averaged over
seeds 0-4, decision threshold = mean of the five validation thresholds.
Panels: (a) highest-scoring true positive, (b) lowest-scoring missed error,
(c) highest-scoring false alarm, (d) lowest-scoring correct phone.
Writes final/qual_<a-d>.png and final/qualitative.json.
Usage: python -m src.plot_qualitative [data/l2arctic] [data/cache]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src import build_cache, cnn, dataset, error_analysis
from src.plot_example import render, write_png
from src.run_ablation import SEEDS

SPEAKER = "YKWK"


def main(root: Path, cache: Path, out: Path) -> dict:
    test = build_cache.load_arrays(cache / "test.npz")
    details = error_analysis.annotation_details(root, dataset.speaker_split()["test"])
    assert np.array_equal(details["label"], test["label"])
    keep = test["speaker"] == SPEAKER
    a = {k: v[keep] for k, v in test.items()}
    d = {k: v[keep] for k, v in details.items()}
    with np.load(cache / "pretrain_norm.npz") as f:
        norm = cnn.Normalizer(f["mean"], f["std"])
    scores, thresholds = [], []
    for seed in SEEDS:
        net = cnn.PhoneCNN()
        net.load_state_dict(torch.load(cache / f"cnn_aug_seed{seed}.pt", map_location="cpu"))
        scores.append(cnn.predict_scores(net, norm, a))
        thresholds.append(json.loads(Path(f"results/cnn_aug_seed{seed}.json").read_text())["threshold_from_val"])
    s, t, y = np.mean(scores, axis=0), float(np.mean(thresholds)), a["label"]
    pred = s >= t
    sub = d["error"] == "s"
    picks = {
        "a": np.flatnonzero(pred & (y == 1) & sub)[np.argmax(s[pred & (y == 1) & sub])],
        "b": np.flatnonzero(~pred & (y == 1))[np.argmin(s[~pred & (y == 1)])],
        "c": np.flatnonzero(pred & (y == 0))[np.argmax(s[pred & (y == 0)])],
        "d": np.flatnonzero(~pred & (y == 0))[np.argmin(s[~pred & (y == 0)])],
    }
    win = a["windows"][list(picks.values())].astype(np.float32)
    lo_hi = (float(np.percentile(win[:, 0], 2)), float(np.percentile(win[:, 0], 98)))
    info = {"threshold": t}
    for k, i in picks.items():
        write_png(out / f"qual_{k}.png", render(a["windows"][i], lo_hi))
        info[k] = {"utterance": str(a["utterance"][i]), "expected": str(d["canonical"][i]),
                   "perceived": str(d["perceived"][i]), "error": str(d["error"][i]),
                   "label": int(y[i]), "score": float(s[i])}
    (out / "qualitative.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/l2arctic"),
                          Path(sys.argv[2] if len(sys.argv) > 2 else "data/cache"), Path("final")), indent=2))
