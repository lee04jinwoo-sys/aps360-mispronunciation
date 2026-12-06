"""speechocean762 test split as new data (results/new_data_protocol.md, Experiment D).

Pure helpers for labels, phones and alignment input; the parquet is unpacked by
src/so_extract.py and aligned with the Montreal Forced Aligner.
"""
import re
from typing import Optional

from src.dataset import PHONE_INDEX

LABEL_CUT = 0.5  # phone accuracy below this = mispronounced (majority of experts scored 0)


def _strip(phone: str) -> str:
    return re.sub(r"\d$", "", phone.strip().upper())


def canonical_phones(utt: dict) -> list[str]:
    return [_strip(p) for w in utt["words"] for p in w["phones"]]


def phone_labels(utt: dict, cut: float = LABEL_CUT) -> list[int]:
    return [int(a < cut) for w in utt["words"] for a in w["phones-accuracy"]]


def in_inventory(utt: dict) -> bool:
    return all(p in PHONE_INDEX for p in canonical_phones(utt))


def alignment_input(utt_id: str, utt: dict) -> tuple[str, dict[str, list[str]]]:
    """Transcript of utterance-unique tokens and a lexicon giving each token the dataset's phones.

    Unique tokens force the aligner to use exactly the canonical pronunciation.
    """
    tokens, lexicon = [], {}
    for i, w in enumerate(utt["words"]):
        tok = f"{utt_id}w{i}"
        tokens.append(tok)
        lexicon[tok] = [p.strip().upper() for p in w["phones"]]
    return " ".join(tokens), lexicon


def match_alignment(canonical: list[str], segments: list[tuple[str, float, float]]
                    ) -> Optional[list[tuple[float, float]]]:
    """(start, end) per canonical phone if the aligned phone sequence is identical, else None."""
    if [p for p, _, _ in segments] != canonical:
        return None
    return [(s, e) for _, s, e in segments]
