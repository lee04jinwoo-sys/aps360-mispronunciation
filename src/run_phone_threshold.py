"""Per-phone thresholds for cnn_aug (results/phone_threshold_protocol.md); writes results/phone_threshold.json.
Usage: python -m src.run_phone_threshold [data/cache]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src import build_cache, cnn, dataset, metrics, phone_threshold as pt
from src.run_ablation import SEEDS


def main(cache: Path) -> dict:
    val = build_cache.load_arrays(cache / "val.npz")
    test = build_cache.load_arrays(cache / "test.npz")
    so = build_cache.load_arrays(cache / "speechocean_test.npz")
    with np.load(cache / "pretrain_norm.npz") as f:
        norm = cnn.Normalizer(f["mean"], f["std"])
    korean = test["speaker"] == "YKWK"
    rows, changed = [], []
    for seed in SEEDS:
        net = cnn.PhoneCNN()
        net.load_state_dict(torch.load(cache / f"cnn_aug_seed{seed}.pt", map_location="cpu"))
        t = json.loads(Path(f"results/cnn_aug_seed{seed}.json").read_text())["threshold_from_val"]
        sv, st, ss = (cnn.predict_scores(net, norm, a) for a in (val, test, so))
        th = pt.fit(val["label"], sv, val["phone"], t)
        changed.append({dataset.PHONES[p]: round(v, 4) for p, v in th.items() if v != t})
        r = {"seed": seed}
        for name, pred_g, pred_p, y in (
            ("test", st >= t, pt.predict(st, test["phone"], th, t), test["label"]),
            ("korean", (st >= t)[korean], pt.predict(st, test["phone"], th, t)[korean], test["label"][korean]),
            ("speechocean", ss >= t, pt.predict(ss, so["phone"], th, t), so["label"]),
            ("val", sv >= t, pt.predict(sv, val["phone"], th, t), val["label"]),
        ):
            r[name] = {"global": metrics.prf(y, pred_g.astype(int)), "per_phone": metrics.prf(y, pred_p)}
        saved = json.loads(Path(f"results/cnn_aug_seed{seed}.json").read_text())["test_overall"]["f1"]
        assert abs(r["test"]["global"]["f1"] - saved) < 2e-3, "global test F1 not reproduced"
        rows.append(r)

    def agg(split, rule, k):
        v = [r[split][rule][k] for r in rows]
        return [float(np.mean(v)), float(np.std(v, ddof=1))]

    summary = {split: {rule: {k: agg(split, rule, k) for k in ("precision", "recall", "f1")}
                       for rule in ("global", "per_phone")} for split in ("val", "test", "korean", "speechocean")}
    diffs = [r["test"]["per_phone"]["f1"] - r["test"]["global"]["f1"] for r in rows]
    result = {
        "primary_test_f1": {"global_mean": summary["test"]["global"]["f1"][0],
                            "per_phone_mean": summary["test"]["per_phone"]["f1"][0],
                            "paired_diffs": diffs, "paired_wins": int(sum(d > 0 for d in diffs)),
                            "per_phone_helps": bool(np.mean(diffs) > 0)},
        "summary_mean_sd": summary,
        "per_seed": rows,
        "phones_with_own_threshold": changed,
    }
    Path("results/phone_threshold.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    r = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/cache"))
    print(json.dumps({k: r[k] for k in ("primary_test_f1", "summary_mean_sd")}, indent=1))
