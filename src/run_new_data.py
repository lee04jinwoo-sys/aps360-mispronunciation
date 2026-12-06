"""Experiments C and D of results/new_data_protocol.md; writes results/new_data.json.

C: L2-ARCTIC test speakers, oracle vs forced-alignment boundaries (needs src.auto_align).
D: speechocean762 test split with MFA boundaries (needs src.so_extract + mfa align).
Every model uses its own L2-ARCTIC validation threshold; nothing is re-tuned.
Usage: python -m src.run_new_data [data/cache] [data/speechocean762]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src import baseline, build_cache, cnn, dataset, features, metrics, speechocean
from src.run_ablation import SEEDS
from src.textgrid import read_phone_tier


def build_speechocean(so_dir: Path) -> tuple[dict, dict]:
    meta = json.loads((so_dir / "meta.json").read_text())
    cols = {k: [] for k in ("windows", "mfcc", "phone", "label", "label_lenient", "speaker", "age", "utterance")}
    counts = {"utterances": len(meta), "no_alignment": 0, "sequence_mismatch": 0, "kept": 0}
    for utt, m in meta.items():
        tg = so_dir / "aligned" / f"spk{m['speaker']}" / f"{utt}.TextGrid"
        if not tg.exists():
            counts["no_alignment"] += 1
            continue
        canon = speechocean.canonical_phones(m)
        spans = speechocean.match_alignment(canon, [(s.canonical, s.start, s.end) for s in read_phone_tier(tg)])
        if spans is None:
            counts["sequence_mismatch"] += 1
            continue
        counts["kept"] += 1
        wave = features.load_audio(so_dir / "corpus" / f"spk{m['speaker']}" / f"{utt}.wav")
        mel, frames = features.log_mel(wave), features.mfcc_frames(wave)
        strict, lenient = speechocean.phone_labels(m), speechocean.phone_labels(m, cut=1.0)
        for ph, (s, e), y, y2 in zip(canon, spans, strict, lenient):
            cols["windows"].append(features.phone_window(mel, s, e).astype(np.float16))
            cols["mfcc"].append(features.mfcc_stats_from_frames(frames, s, e))
            cols["phone"].append(dataset.PHONE_INDEX[ph])
            cols["label"].append(y)
            cols["label_lenient"].append(y2)
            cols["speaker"].append(m["speaker"])
            cols["age"].append(m["age"])
            cols["utterance"].append(utt)
    a = {
        "windows": np.array(cols["windows"], dtype=np.float16).reshape(-1, 2, features.N_MELS, features.WINDOW_FRAMES),
        "mfcc": np.array(cols["mfcc"], dtype=np.float32).reshape(-1, 78),
        "phone": np.array(cols["phone"], dtype=np.int64),
        "label": np.array(cols["label"], dtype=np.int64),
        "label_lenient": np.array(cols["label_lenient"], dtype=np.int64),
        "speaker": np.array(cols["speaker"], dtype="<U8"),
        "age": np.array(cols["age"], dtype=np.int64),
        "utterance": np.array(cols["utterance"], dtype="<U16"),
    }
    return a, counts


class Models:
    """Baseline (retrained deterministically) and the cnn_pt / cnn_aug checkpoints."""

    def __init__(self, cache: Path):
        train = build_cache.load_arrays(cache / "train.npz")
        self.base, self.scaler = baseline.train(train)
        self.base_t = json.loads(Path("results/baseline.json").read_text())["threshold_from_val"]
        with np.load(cache / "pretrain_norm.npz") as f:
            self.norm = cnn.Normalizer(f["mean"], f["std"])
        self.cnns = {}
        for tag in ("cnn_pt", "cnn_aug"):
            for seed in SEEDS:
                net = cnn.PhoneCNN()
                net.load_state_dict(torch.load(cache / f"{tag}_seed{seed}.pt", map_location="cpu"))
                t = json.loads(Path(f"results/{tag}_seed{seed}.json").read_text())["threshold_from_val"]
                self.cnns.setdefault(tag, []).append((net, t))

    def score(self, a: dict) -> dict:
        out = {"baseline": [(baseline.predict_scores(self.base, self.scaler, a), self.base_t)]}
        for tag, runs in self.cnns.items():
            out[tag] = [(cnn.predict_scores(net, self.norm, a), t) for net, t in runs]
        return out


def summarize(y: np.ndarray, scored: dict) -> dict:
    res = {}
    for name, runs in scored.items():
        prf = [metrics.prf(y, (s >= t).astype(int)) for s, t in runs]
        aucs = [metrics.auc(y, s) for s, _ in runs]
        res[name] = {
            **{k: float(np.mean([p[k] for p in prf])) for k in ("precision", "recall", "f1")},
            "f1_sd": float(np.std([p["f1"] for p in prf], ddof=1)) if len(prf) > 1 else 0.0,
            "f1_per_seed": [p["f1"] for p in prf],
            "auc": float(np.mean(aucs)),
        }
    rate = float(y.mean())
    res["always_mispronounced"] = {"precision": rate, "recall": 1.0, "f1": 2 * rate / (1 + rate)}
    res["n"], res["error_rate"] = int(len(y)), rate
    return res


def main(cache: Path, so_dir: Path) -> dict:
    models = Models(cache)
    result = {}

    test = build_cache.load_arrays(cache / "test.npz")
    saved = json.loads(Path("results/baseline.json").read_text())["test_overall"]["f1"]
    got = summarize(test["label"], {"b": models.score(test)["baseline"]})["b"]["f1"]
    assert abs(got - saved) < 2e-3, f"baseline not reproduced ({got:.4f} vs {saved:.4f})"

    if (cache / "test_auto.npz").exists():
        auto = build_cache.load_arrays(cache / "test_auto.npz")
        oracle = build_cache.load_arrays(cache / "test_oracle_kept.npz")
        assert np.array_equal(auto["label"], oracle["label"])
        result["experiment_C_l2arctic_test"] = {
            "oracle_boundaries": summarize(oracle["label"], models.score(oracle)),
            "forced_alignment_boundaries": summarize(auto["label"], models.score(auto)),
        }

    if (so_dir / "meta.json").exists():
        a, counts = build_speechocean(so_dir)
        build_cache.save_arrays(a, cache / "speechocean_test.npz")
        scored = models.score(a)
        child = a["age"] < 18
        result["experiment_D_speechocean762"] = {
            "counts": counts,
            "primary_label_accuracy_below_0.5": summarize(a["label"], scored),
            "sensitivity_label_accuracy_below_1.0": summarize(a["label_lenient"], scored),
            "adults_only": summarize(a["label"][~child], {k: [(s[~child], t) for s, t in v] for k, v in scored.items()}),
            "children_only": summarize(a["label"][child], {k: [(s[child], t) for s, t in v] for k, v in scored.items()}),
        }
    Path("results/new_data.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    r = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/cache"),
             Path(sys.argv[2] if len(sys.argv) > 2 else "data/speechocean762"))
    print(json.dumps(r, indent=2))
