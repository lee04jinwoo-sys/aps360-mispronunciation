"""Self-recorded Korean test set (results/self_record_protocol.md); writes results/self_record.json.

  python -m src.run_self_record prepare     # 16 kHz MFA corpus + lexicon in data/self_recorded
  (mfa align --clean --single_speaker corpus lexicon.txt english_us_arpa aligned)
  python -m src.run_self_record evaluate
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.stats import binomtest

from src import dataset, features, metrics, self_record as sr, speechocean
from src.run_new_data import Models, summarize
from src.textgrid import read_phone_tier

ROOT = Path("data/self_recorded")
READINGS = ("correct", "error")


def flag_counts(phone, frac, names) -> dict:
    """Per phone name: instances and how many a majority of seeds flag (frac > 0.5)."""
    return {n: {"n": int((phone == n).sum()), "flagged": int((frac[phone == n] > 0.5).sum())} for n in names}


def prompts() -> list[dict]:
    return json.loads(Path("results/self_record_prompts.json").read_text())


def prepare() -> None:
    corpus = ROOT / "corpus" / "author"
    corpus.mkdir(parents=True, exist_ok=True)
    lexicon = {}
    for p in prompts():
        for r in READINGS:
            utt = sr.utt_id(p["id"], r)
            wave = features.load_audio(ROOT / "wav" / f"{p['id']}_{r}.wav")
            sf.write(corpus / f"{utt}.wav", wave, features.SAMPLE_RATE)
            text, lex = sr.alignment_input(utt, p["words"])
            (corpus / f"{utt}.lab").write_text(text + "\n")
            lexicon.update(lex)
    (ROOT / "lexicon.txt").write_text("".join(f"{t}\t{' '.join(ps)}\n" for t, ps in lexicon.items()))


def build() -> tuple[dict, dict]:
    cols = {k: [] for k in ("windows", "mfcc", "phone", "label", "reading", "prompt", "pos", "planned_type")}
    counts = {"readings": 0, "no_alignment": 0, "sequence_mismatch": 0, "kept": 0}
    for p in prompts():
        canon = sr.canonical_phones(p["words"])
        planned = {}
        flat = [(wi, pi) for wi, (_, ps) in enumerate(p["words"]) for pi in range(len(ps))]
        for e in p["errors"]:
            planned[flat.index((e["word"], e["phone"]))] = e["canonical"]
        for r in READINGS:
            counts["readings"] += 1
            utt = sr.utt_id(p["id"], r)
            tg = ROOT / "aligned" / f"{utt}.TextGrid"
            if not tg.exists():
                tg = ROOT / "aligned" / "author" / f"{utt}.TextGrid"
            if not tg.exists():
                counts["no_alignment"] += 1
                continue
            spans = speechocean.match_alignment(canon, [(s.canonical, s.start, s.end) for s in read_phone_tier(tg)])
            if spans is None:
                counts["sequence_mismatch"] += 1
                continue
            counts["kept"] += 1
            wave = features.load_audio(ROOT / "corpus" / "author" / f"{utt}.wav")
            mel, frames = features.log_mel(wave), features.mfcc_frames(wave)
            for i, (ph, (s, e), y) in enumerate(zip(canon, spans, sr.labels(p["words"], p["errors"], r))):
                cols["windows"].append(features.phone_window(mel, s, e).astype(np.float16))
                cols["mfcc"].append(features.mfcc_stats_from_frames(frames, s, e))
                cols["phone"].append(dataset.PHONE_INDEX[ph])
                cols["label"].append(y)
                cols["reading"].append(r)
                cols["prompt"].append(p["id"])
                cols["pos"].append(i)
                cols["planned_type"].append(planned.get(i, ""))
    a = {
        "windows": np.array(cols["windows"], dtype=np.float16).reshape(-1, 2, features.N_MELS, features.WINDOW_FRAMES),
        "mfcc": np.array(cols["mfcc"], dtype=np.float32).reshape(-1, 78),
        "phone": np.array(cols["phone"], dtype=np.int64),
        "label": np.array(cols["label"], dtype=np.int64),
    }
    meta = {k: np.array(cols[k]) for k in ("reading", "prompt", "pos", "planned_type")}
    return {**a, **meta}, counts


def evaluate(cache: Path = Path("data/cache")) -> dict:
    a, counts = build()
    y = a["label"]
    scored = Models(cache).score(a)
    aug = scored["cnn_aug"]
    pred = np.mean([(s >= t) for s, t in aug], axis=0)  # fraction of seeds flagging
    seed_mean = np.mean([s for s, _ in aug], axis=0)
    res = {"counts": counts, "n_phones": int(len(y)), "n_planned_errors_kept": int(y.sum()),
           "primary_all_phones": summarize(y, scored),
           "reference_l2arctic_korean_f1_cnn_aug": 0.499}
    res["meets_expectation"] = bool(res["primary_all_phones"]["cnn_aug"]["f1"] > res["primary_all_phones"]["baseline"]["f1"]
                                    and res["primary_all_phones"]["cnn_aug"]["f1"] > res["primary_all_phones"]["always_mispronounced"]["f1"])
    res["recall_by_type_cnn_aug"] = {
        t: {"n": int((a["planned_type"] == t)[a["reading"] == "error"].sum()),
            "recall": float(pred[(a["planned_type"] == t) & (a["reading"] == "error")].mean())}
        for t in sr.SUBS}
    corr = a["reading"] == "correct"
    names = np.array(dataset.PHONES)[a["phone"]]
    res["block1_flags_by_phone_cnn_aug"] = flag_counts(names[corr], pred[corr], sr.SUBS)
    res["false_alarm_rate_block1"] = {name: float(np.mean([(s[corr] >= t).mean() for s, t in runs]))
                                      for name, runs in scored.items()}
    # paired: same planned phone position, error vs correct reading
    key = {(p, i): k for k, (p, i, r) in enumerate(zip(a["prompt"], a["pos"], a["reading"])) if r == "correct"}
    pairs = [(k, key[(p, i)]) for k, (p, i, r, t) in enumerate(zip(a["prompt"], a["pos"], a["reading"], a["planned_type"]))
             if r == "error" and t and (p, i) in key]
    wins = sum(seed_mean[e] > seed_mean[c] for e, c in pairs)
    res["paired_cnn_aug"] = {"pairs": len(pairs), "wins": int(wins),
                             "win_rate": float(wins / len(pairs)) if pairs else None,
                             "sign_test_p": float(binomtest(int(wins), len(pairs)).pvalue) if pairs else None,
                             "mean_score_error": float(np.mean([seed_mean[e] for e, _ in pairs])) if pairs else None,
                             "mean_score_correct": float(np.mean([seed_mean[c] for _, c in pairs])) if pairs else None}
    by_type = {}
    for t in sr.SUBS:
        tp = [(e, c) for e, c in pairs if a["planned_type"][e] == t]
        if tp:
            by_type[t] = {"pairs": len(tp), "wins": int(sum(seed_mean[e] > seed_mean[c] for e, c in tp))}
    res["paired_cnn_aug_by_type"] = by_type
    Path("results/self_record.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        print(json.dumps(evaluate(), indent=1))
