"""Train the CNN and write results/<tag>_seed<seed>.json and results/<tag>_history_seed<seed>.json.

Early stopping and the decision threshold use the validation speakers only; the
test speakers are scored once at the end.
Usage: python -m src.run_cnn [data/cache] [seed] [--pretrained | --augment | --dhth]
  default: from scratch (tag "cnn");
  --pretrained: encoder and input statistics from src.run_pretrain (tag "cnn_pt");
  --augment: as --pretrained plus training-time augmentation (tag "cnn_aug");
  --dhth: as --pretrained, but trained, early-stopped and tested on DH and TH
          instances only (tag "cnn_dhth"). See results/augment_dhth_protocol.md.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src import build_cache, cnn, dataset, metrics

DHTH = ("DH", "TH")
FLAGS = {"--pretrained": "cnn_pt", "--augment": "cnn_aug", "--dhth": "cnn_dhth"}


def phone_subset(a: dict, phones=DHTH) -> dict:
    """Keep only instances whose expected phone is in `phones`."""
    keep = np.isin(a["phone"], [dataset.PHONE_INDEX[p] for p in phones])
    return {k: v[keep] for k, v in a.items()}


def main(cache: Path, seed: int = 0, mode: str = "scratch") -> dict:
    train = build_cache.load_arrays(cache / "train.npz")
    val = build_cache.load_arrays(cache / "val.npz")
    test = build_cache.load_arrays(cache / "test.npz")

    tag, init, norm = "cnn", None, None
    if mode != "scratch":
        tag = FLAGS[f"--{mode}"]
        init = torch.load(cache / "pretrain_encoder.pt", map_location="cpu")
        with np.load(cache / "pretrain_norm.npz") as f:
            norm = cnn.Normalizer(f["mean"], f["std"])
    if mode == "dhth":
        train, val, test = phone_subset(train), phone_subset(val), phone_subset(test)

    start = time.time()
    model, norm, hist = cnn.train_model(train, val, seed=seed, init_encoder=init, norm=norm,
                                        augment=(mode == "augment"))
    minutes = (time.time() - start) / 60
    torch.save(model.state_dict(), cache / f"{tag}_seed{seed}.pt")

    scores = cnn.predict_scores(model, norm, test)
    pred = (scores >= hist["threshold"]).astype(int)
    y = test["label"]
    korean = test["speaker"] == "YKWK"
    desc = {"scratch": "trained from scratch", "pretrained": "encoder pre-trained as phone classifier",
            "augment": "pre-trained encoder + shift/frequency/time-mask augmentation",
            "dhth": "pre-trained encoder, trained and evaluated on DH/TH instances only"}[mode]
    result = {
        "model": "PhoneCNN (4 conv blocks, GAP, 16-d phone embedding, MLP head), " + desc,
        "seed": seed,
        "device": "mps" if torch.backends.mps.is_available() else "cpu",
        "train_minutes": round(minutes, 1),
        "parameters": sum(p.numel() for p in cnn.PhoneCNN().parameters()),
        "epochs_run": len(hist["val_f1"]),
        "best_epoch": hist["best_epoch"],
        "threshold_from_val": hist["threshold"],
        "val_f1_best": max(hist["val_f1"]),
        "test_overall": metrics.prf(y, pred),
        "test_korean_YKWK": metrics.prf(y[korean], pred[korean]),
        "test_by_l1": metrics.prf_by_l1(y, pred, test["speaker"]),
        "n_test": int(len(y)),
    }
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{tag}_seed{seed}.json").write_text(json.dumps(result, indent=2))
    Path(f"results/{tag}_history_seed{seed}.json").write_text(json.dumps(hist, indent=2))
    return result


if __name__ == "__main__":
    flags = [a for a in sys.argv[1:] if a in FLAGS]
    if len(flags) > 1:
        sys.exit("use at most one of " + ", ".join(FLAGS))
    args = [a for a in sys.argv[1:] if a not in FLAGS]
    r = main(Path(args[0] if args else "data/cache"), int(args[1]) if len(args) > 1 else 0,
             mode=flags[0][2:] if flags else "scratch")
    print(json.dumps(r, indent=2))
