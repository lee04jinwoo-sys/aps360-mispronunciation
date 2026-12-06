"""Unpack the speechocean762 test parquet into an MFA corpus.

Writes <out>/corpus/<speaker>/<utt>.wav and .lab, <out>/lexicon.txt and
<out>/meta.json (words, speaker, age per utterance). Needs pyarrow, which the
project environment does not carry:
  uv run --no-project --with pyarrow --with soundfile --with numpy \
      python -m src.so_extract data/speechocean762/test.parquet data/speechocean762
"""
import io
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

from src import speechocean as so


def main(parquet: Path, out: Path) -> None:
    rows = pq.read_table(parquet).to_pylist()
    lexicon, meta, skipped = {}, {}, 0
    for i, r in enumerate(rows):
        if not so.in_inventory(r):
            skipped += 1
            continue
        utt = f"so{i:04d}"
        spk_dir = out / "corpus" / f"spk{r['speaker']}"
        spk_dir.mkdir(parents=True, exist_ok=True)
        wave, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        sf.write(spk_dir / f"{utt}.wav", wave, sr)
        text, lex = so.alignment_input(utt, r)
        (spk_dir / f"{utt}.lab").write_text(text + "\n")
        lexicon.update(lex)
        meta[utt] = {"speaker": r["speaker"], "age": r["age"], "sr": sr, "words": r["words"]}
    (out / "lexicon.txt").write_text("".join(f"{t}\t{' '.join(p)}\n" for t, p in lexicon.items()))
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{len(meta)} utterances written, {skipped} skipped (phone outside inventory)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
