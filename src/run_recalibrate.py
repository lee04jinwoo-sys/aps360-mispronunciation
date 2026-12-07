"""Threshold recalibration on speechocean762 (results/recalibration_protocol.md); writes results/recalibration.json.
Usage: python -m src.run_recalibrate [data/cache]
"""
import json
import sys
from pathlib import Path

import numpy as np

from src import build_cache, recalibrate as rc
from src.run_new_data import Models

SPLITS = range(20)
SIZES = ("5", "10", "all")


def main(cache: Path) -> dict:
    so = build_cache.load_arrays(cache / "speechocean_test.npz")
    y, spk = so["label"], so["speaker"]
    is_child = {s: bool(so["age"][spk == s][0] < 18) for s in np.unique(spk)}
    scored = Models(cache).score(so)
    saved = json.loads(Path("results/new_data.json").read_text())["experiment_D_speechocean762"]
    out = {}
    for name in ("baseline", "cnn_aug"):
        runs = [[rc.evaluate_split(y, s, spk, is_child, t, i, (5, 10, None)) for i in SPLITS] for s, t in scored[name]]
        f1_seed_orig = [np.mean([r["original"]["f1"] for r in rs]) for rs in runs]

        def mean(get):
            return float(np.mean([get(r) for rs in runs for r in rs]))

        res = {"original": {k: mean(lambda r: r["original"][k]) for k in ("precision", "recall", "f1")},
               "oracle": {k: mean(lambda r: r["oracle"][k]) for k in ("precision", "recall", "f1", "threshold")},
               "original_threshold": [float(t) for _, t in scored[name]]}
        for size in SIZES:
            res[f"recalibrated_{size}"] = {k: mean(lambda r: r["recalibrated"][size][k])
                                           for k in ("precision", "recall", "f1", "threshold")}
            res[f"recalibrated_{size}"]["f1_per_seed"] = [
                float(np.mean([r["recalibrated"][size]["f1"] for r in rs])) for rs in runs]
            res[f"recalibrated_{size}"]["gap_closed"] = rc.gap_closed(
                res["original"]["f1"], res[f"recalibrated_{size}"]["f1"], res["oracle"]["f1"])
        res["original"]["f1_per_seed"] = [float(v) for v in f1_seed_orig]
        res["recalibration_helps"] = res["recalibrated_all"]["f1"] > res["original"]["f1"]
        res["always_mispronounced_f1"] = mean(lambda r: r["always_mispronounced_f1"])
        out[name] = res
        # sanity: the full-data F1 with the original threshold matches Experiment D
        full = saved["primary_label_accuracy_below_0.5"][name]["f1"]
        got = float(np.mean([((s >= t) & (y == 1)).sum() * 2 / ((s >= t).sum() + y.sum()) for s, t in scored[name]]))
        assert abs(got - full) < 2e-3, f"{name} Experiment D F1 not reproduced ({got:.4f} vs {full:.4f})"
    out["cnn_above_baseline_after_recalibration"] = out["cnn_aug"]["recalibrated_all"]["f1"] > out["baseline"]["recalibrated_all"]["f1"]
    out["n_splits"], out["n_eval_speakers"] = len(SPLITS), len(rc.split_speakers(spk, is_child, 0)[1])
    Path("results/recalibration.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/cache")), indent=1))
