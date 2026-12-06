"""Extra numbers for the final report: P/R spread per model and test AUC. Writes results/final_numbers.json.
Usage: python -m src.final_numbers [data/cache]
"""
import json
import sys
from pathlib import Path

import numpy as np

from src import baseline, build_cache, cnn, metrics
from src.run_ablation import SEEDS
from src.run_new_data import Models


def main(cache: Path) -> dict:
    test = build_cache.load_arrays(cache / "test.npz")
    y = test["label"]
    models = Models(cache)
    scored = models.score(test)
    train = build_cache.load_arrays(cache / "train.npz")
    scratch_norm = cnn.fit_normalizer(train["windows"])
    import torch
    runs = []
    for seed in SEEDS:
        net = cnn.PhoneCNN()
        net.load_state_dict(torch.load(cache / f"cnn_seed{seed}.pt", map_location="cpu"))
        t = json.loads(Path(f"results/cnn_seed{seed}.json").read_text())["threshold_from_val"]
        runs.append((cnn.predict_scores(net, scratch_norm, test), t))
    scored["cnn_scratch"] = runs
    out = {}
    for name, rs in scored.items():
        prf = [metrics.prf(y, (s >= t).astype(int)) for s, t in rs]
        out[name] = {k: [float(np.mean([p[k] for p in prf])), float(np.std([p[k] for p in prf], ddof=1)) if len(prf) > 1 else 0.0]
                     for k in ("precision", "recall", "f1")}
        aucs = [metrics.auc(y, s) for s, _ in rs]
        out[name]["auc"] = [float(np.mean(aucs)), float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0]
    Path("results/final_numbers.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/cache")), indent=1))
