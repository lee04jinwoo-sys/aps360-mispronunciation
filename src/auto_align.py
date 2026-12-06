"""Experiment C (results/new_data_protocol.md): L2-ARCTIC test phones with forced-alignment boundaries.

Usage: python -m src.auto_align [data/l2arctic] [data/cache]
Writes <cache>/test_auto.npz and <cache>/test_oracle_kept.npz (same phones, oracle boundaries).
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src import build_cache, dataset, features, speechocean
from src.textgrid import PhoneSegment, read_phone_tier


@dataclass(frozen=True)
class Pair:
    phone: str
    label: int
    oracle: tuple[float, float]
    auto: tuple[float, float]


def paired_spans(annotation: list[PhoneSegment], aligned: list[PhoneSegment]) -> Optional[list[Pair]]:
    labelled = [(s, dataset.segment_label(s)) for s in annotation]
    labelled = [(s, y) for s, y in labelled if y is not None]
    spans = speechocean.match_alignment([s.canonical for s, _ in labelled],
                                        [(a.canonical, a.start, a.end) for a in aligned])
    if spans is None:
        return None
    return [Pair(s.canonical, y, (s.start, s.end), span) for (s, y), span in zip(labelled, spans)]


def build(root: Path, speakers: list[str]) -> tuple[dict, dict, dict]:
    out = {k: {"windows": [], "mfcc": [], "phone": [], "label": [], "speaker": [], "utterance": []}
           for k in ("auto", "oracle")}
    counts = {"kept": 0, "dropped": 0}
    for spk in speakers:
        for ann_path in sorted((root / spk / "annotation").glob("*.TextGrid")):
            pairs = paired_spans(read_phone_tier(ann_path), read_phone_tier(root / spk / "textgrid" / ann_path.name))
            if pairs is None:
                counts["dropped"] += 1
                continue
            counts["kept"] += 1
            wave = features.load_audio(root / spk / "wav" / f"{ann_path.stem}.wav")
            mel, frames = features.log_mel(wave), features.mfcc_frames(wave)
            for p in pairs:
                for kind, (s, e) in (("auto", p.auto), ("oracle", p.oracle)):
                    o = out[kind]
                    o["windows"].append(features.phone_window(mel, s, e).astype(np.float16))
                    o["mfcc"].append(features.mfcc_stats_from_frames(frames, s, e))
                    o["phone"].append(dataset.PHONE_INDEX[p.phone])
                    o["label"].append(p.label)
                    o["speaker"].append(spk)
                    o["utterance"].append(ann_path.stem)
    arrays = {}
    for kind, o in out.items():
        arrays[kind] = {
            "windows": np.array(o["windows"], dtype=np.float16).reshape(-1, 2, features.N_MELS, features.WINDOW_FRAMES),
            "mfcc": np.array(o["mfcc"], dtype=np.float32).reshape(-1, 78),
            "phone": np.array(o["phone"], dtype=np.int64), "label": np.array(o["label"], dtype=np.int64),
            "speaker": np.array(o["speaker"], dtype="<U8"), "utterance": np.array(o["utterance"], dtype="<U16"),
        }
    return arrays["auto"], arrays["oracle"], counts


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/l2arctic")
    cache = Path(sys.argv[2] if len(sys.argv) > 2 else "data/cache")
    auto, oracle, counts = build(root, dataset.speaker_split()["test"])
    build_cache.save_arrays(auto, cache / "test_auto.npz")
    build_cache.save_arrays(oracle, cache / "test_oracle_kept.npz")
    print(counts, len(auto["label"]), "phones")
