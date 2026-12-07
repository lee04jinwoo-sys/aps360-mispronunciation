"""Pick the self-recording prompts by a fixed rule; writes results/self_record_prompts.json.

Rule (results/self_record_protocol.md): ARCTIC sentences with an L2-ARCTIC annotation,
5-10 words, all phones in the inventory, at least three words containing a planned
substitution and at least two distinct substitution types; first 24 by utterance id.
Usage: python -m src.make_prompts [data/l2arctic]
"""
import collections
import json
import sys
from pathlib import Path

from src import self_record as sr

N_PROMPTS = 24


def main(root: Path) -> list[dict]:
    files = {}
    for tg in sorted(root.glob("*/annotation/*.TextGrid")):
        files.setdefault(tg.stem, tg)  # first speaker alphabetically
    prompts = []
    for utt, tg in sorted(files.items()):
        words = sr.read_words_phones(tg)
        if not (5 <= len(words) <= 10) or not sr.in_inventory(words):
            continue
        errs = sr.choose_errors(words)
        if len(errs) < 3 or len({e["canonical"] for e in errs}) < 2:
            continue
        prompts.append({"id": utt, "source": str(tg.relative_to(root)), "words": words, "errors": errs})
        if len(prompts) == N_PROMPTS:
            break
    Path("results/self_record_prompts.json").write_text(json.dumps(prompts, indent=1))
    return prompts


if __name__ == "__main__":
    p = main(Path(sys.argv[1] if len(sys.argv) > 1 else "data/l2arctic"))
    n = sum(len(sr.canonical_phones(x["words"])) for x in p)
    print(len(p), "prompts,", n, "phones per reading,", 3 * len(p), "planned errors")
    print(collections.Counter(e["canonical"] for x in p for e in x["errors"]))
    for x in p:
        print(x["id"], " ".join(w for w, _ in x["words"]), "|", [(x["words"][e["word"]][0], e["canonical"] + ">" + e["substitute"]) for e in x["errors"]])
