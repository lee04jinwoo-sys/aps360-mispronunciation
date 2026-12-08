# Phone-Level Mispronunciation Detection for Korean Learners of English

APS360 (Applied Fundamentals of Deep Learning, U of T, Fall 2026) individual project.

Given a recording of a read English sentence and its canonical phone sequence, classify each phone as
correctly pronounced or mispronounced, using a CNN (260,577 parameters) over a 300 ms log-mel window
around the phone plus an embedding of the expected phone.

## Data

- [L2-ARCTIC v5.0](https://psi.engr.tamu.edu/l2-arctic-corpus/) (CC BY-NC 4.0): training, validation and
  the six standard test speakers (one per L1, speaker-disjoint 12/6/6 split).
- [speechocean762](https://www.openslr.org/101/): new-data test set (Mandarin L1, adults and children).
- Own recordings: 24 ARCTIC sentences read by the author (Korean L1), once correctly and once with three
  planned substitutions each. Audio is not published; prompts, labels and scores are.

No audio is redistributed here. Put your own copies under `data/`.

## Layout

- `proposal/`, `progress/`, `final/`: LaTeX sources of the three reports
- `src/`: data processing, models and experiment scripts
- `tests/`: unit tests (`python -m pytest -q`)
- `tools/record_self.py`: recorder used for the own-recordings test set
- `results/`: every number in the reports, as JSON, with the protocols (`*_protocol.md`) committed before the results

## Final results

### L2-ARCTIC test speakers (`results/final_numbers.json`, `results/phone_threshold.json`)

29,786 phones, 13.9% mispronounced. Thresholds and early stopping use validation speakers only.
Mean ± sd over training seeds 0-4.

| | Precision | Recall | F1 | AUC | F1 (Korean, YKWK) |
|---|---|---|---|---|---|
| Always "mispronounced" | 0.139 | 1.000 | 0.244 | - | 0.215 |
| Baseline (MFCC + logistic regression) | 0.335 | 0.604 | 0.431 | 0.776 | 0.461 |
| CNN from scratch | 0.383 ± .031 | 0.550 ± .042 | 0.450 ± .013 | 0.790 | 0.480 ± .019 |
| + pre-trained encoder | 0.390 ± .027 | 0.572 ± .038 | 0.462 ± .010 | 0.800 | 0.486 ± .009 |
| + augmentation (final) | 0.396 ± .025 | 0.592 ± .010 | 0.474 ± .016 | 0.812 | 0.499 ± .015 |
| + per-phone thresholds | 0.418 ± .017 | 0.568 ± .019 | 0.481 ± .011 | 0.812 | 0.502 ± .011 |

Pre-training: 40-way phone classifier on 547,208 forced-alignment segments from unannotated utterances of
non-test speakers (`results/pretrain_protocol.md`). A DH/TH specialist raises TH F1 from 0.608 to 0.751
(`results/augment_dhth.json`).

### New data (`results/new_data.json`, `results/self_record.json`)

Nothing is retrained or re-tuned; every model keeps its L2-ARCTIC validation threshold. Criteria were
committed before scoring.

| Setting | Phones | Errors | Always | Baseline | CNN | CNN AUC | Criterion |
|---|---|---|---|---|---|---|---|
| L2-ARCTIC test, manual boundaries | 29,786 | 13.9% | 0.244 | 0.431 | 0.474 | 0.812 | met |
| Same speakers, MFA boundaries | 26,523 | 13.8% | 0.243 | 0.424 | 0.464 | 0.807 | met |
| speechocean762 | 43,240 | 2.9% | 0.057 | 0.070 | 0.095 | 0.686 | met |
| Own Korean recordings | 1,282 | 5.4% | 0.102 | 0.251 | 0.241 | 0.786 | not met |

Recalibrating the threshold on half of the speechocean762 speakers raises CNN F1 from 0.098 to 0.116
(oracle 0.127; `results/recalibration.json`), so the wrong threshold explains only a small part of the drop.

### What the results say

- The CNN beats the baseline on L2-ARCTIC and on speechocean762, but not on the own recordings.
- On the most error-prone phones (DH, Z, TH) the models largely learn how often a phone is wrong in
  L2-ARCTIC rather than what was said; this prior carries over to new speakers and lowers precision.
- Limits: one test speaker per L1; the own recordings have one speaker and planned errors, and the
  correct readings may contain unlabelled accent errors.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m src.build_cache data/l2arctic data/cache
python -m src.run_baseline
python -m src.pretrain data/l2arctic data/cache
python -m src.run_pretrain data/cache
for s in 0 1 2 3 4; do
  python -m src.run_cnn data/cache $s
  python -m src.run_cnn data/cache $s --pretrained
  python -m src.run_cnn data/cache $s --augment
  python -m src.run_cnn data/cache $s --dhth
done
python -m src.run_ablation data/l2arctic data/cache
python -m src.run_error_analysis data/l2arctic data/cache
python -m src.run_dhth data/cache
python -m src.run_phone_threshold data/cache
python -m src.final_numbers data/cache
python -m src.auto_align data/l2arctic data/cache
python -m src.so_extract data/speechocean762/test.parquet data/speechocean762
python -m src.run_new_data data/cache data/speechocean762
python -m src.run_recalibrate data/cache
python -m src.run_self_record prepare   # then MFA alignment, see the module docstring
python -m src.run_self_record evaluate
python -m pytest -q
```
