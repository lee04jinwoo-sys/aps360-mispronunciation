"""Self-recorded Korean-accented test set (results/self_record_protocol.md).

Each prompt is an ARCTIC sentence read twice by the author: once as correctly as
possible and once with planned substitutions typical of Korean learners. The
canonical words and phones come from the L2-ARCTIC annotation of the sentence.
"""
import re
from pathlib import Path

from src.dataset import PHONE_INDEX
from src.textgrid import SILENCE

# planned substitutions (canonical -> what the reader says instead), all common for Korean L1
SUBS = {"DH": "D", "TH": "S", "Z": "S", "V": "B", "F": "P", "R": "L"}
HINTS = {"DH": "th(the) → d", "TH": "th(think) → s", "Z": "z → s", "V": "v → b", "F": "f → p", "R": "r → l"}

_INTERVAL = re.compile(r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "((?:[^"]|"")*)"', re.S)


def _tier(text: str, name: str) -> list[tuple[float, float, str]]:
    m = re.search(rf'name = "{name}".*?(?=item \[\d+\]:|\Z)', text, re.S)
    return [(float(a), float(b), t.strip()) for a, b, t in _INTERVAL.findall(m.group(0))]


def _strip(p: str) -> str:
    return p.rstrip("012")


def read_words_phones(path: Path) -> list[tuple[str, list[str]]]:
    """[(word, canonical phones with stress)] from an annotation TextGrid; additions and silences skipped."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    words = [(a, b, w.lower()) for a, b, w in _tier(text, "words") if w and w.upper() not in SILENCE]
    out = [(w, []) for _, _, w in words]
    for a, b, label in _tier(text, "phones"):
        parts = [p.strip() for p in label.split(",")]
        if len(parts) == 3 and parts[2].lower() == "a":
            continue
        canon = re.sub(r"[^A-Z0-2]", "", parts[0].upper())
        if _strip(canon) in SILENCE:
            continue
        mid = (a + b) / 2
        for i, (wa, wb, _) in enumerate(words):
            if wa <= mid <= wb:
                out[i][1].append(canon)
                break
    return out


def canonical_phones(words) -> list[str]:
    return [_strip(p) for _, ps in words for p in ps]


def in_inventory(words) -> bool:
    return all(p in PHONE_INDEX for p in canonical_phones(words)) and all(ps for _, ps in words)


def choose_errors(words, max_errors: int = 3) -> list[dict]:
    """At most one planned substitution per word; distinct substitution types first, then repeats.

    R is planned only before a vowel (stress digit): Korean readers drop a final R rather than say L.
    """
    cands = []
    for wi, (_, ps) in enumerate(words):
        cands.append([(pi, _strip(p)) for pi, p in enumerate(ps) if _strip(p) in SUBS
                      and (_strip(p) != "R" or (pi + 1 < len(ps) and ps[pi + 1][-1:] in "012" and ps[pi + 1][-1:] != ""))])
    chosen, used_types = {}, set()
    for spread in (True, False):
        for wi, cs in enumerate(cands):
            if len(chosen) == max_errors:
                break
            if wi in chosen:
                continue
            for pi, c in cs:
                if spread and c in used_types:
                    continue
                chosen[wi] = (pi, c)
                used_types.add(c)
                break
    return [{"word": wi, "phone": pi, "canonical": c, "substitute": SUBS[c]} for wi, (pi, c) in sorted(chosen.items())]


def labels(words, errors: list[dict], reading: str) -> list[int]:
    marked = {(e["word"], e["phone"]) for e in errors} if reading == "error" else set()
    return [int((wi, pi) in marked) for wi, (_, ps) in enumerate(words) for pi in range(len(ps))]


def utt_id(prompt_id: str, reading: str) -> str:
    return f"sr{prompt_id.split('_')[-1]}{reading[0]}"


def alignment_input(utt: str, words) -> tuple[str, dict[str, list[str]]]:
    """Utterance-unique tokens whose only pronunciation is the canonical one (as for speechocean762)."""
    tokens = [f"{utt}w{i}" for i in range(len(words))]
    return " ".join(tokens), {t: list(ps) for t, (_, ps) in zip(tokens, words)}
