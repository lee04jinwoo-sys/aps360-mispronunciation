# New-data and automatic-alignment evaluation: protocol (written 2026-12-06, before any model is run on this data)

Only the schema of the speechocean762 test split has been looked at (column
names and one utterance). No model has been scored on it.

## Models evaluated (fixed now, none retrained or re-tuned)

- Baseline: MFCC statistics + logistic regression, retrained exactly as
  `src/run_baseline.py` (deterministic), with its L2-ARCTIC validation threshold.
- `cnn_pt` seeds 0-4 and `cnn_aug` seeds 0-4, each with its own L2-ARCTIC
  validation threshold (`threshold_from_val`).
- Always-"mispronounced" reference.
All results are reported; the protocol does not pick one model after seeing
results.

## Experiment C: automatic instead of hand-marked boundaries (L2-ARCTIC test speakers)

The same six test speakers and labels as before, but each phone window is cut
at the boundaries of the corpus's forced-alignment TextGrid (`textgrid/`)
instead of the annotators' boundaries. A phone is matched to the alignment by
position within the utterance after the canonical sequences are checked to be
identical; utterances where they differ are dropped and counted. Deleted
phones have no aligned segment of their own only if the sequences differ;
otherwise they inherit the aligned segment at their position.
Report F1 per model with oracle vs automatic boundaries on the kept utterances.

## Experiment D: new data (speechocean762 test split)

- Data: the 2,500-utterance test split of speechocean762 (Hugging Face
  `mispeech/speechocean762`), never used for training, tuning or threshold
  selection. Speakers are Mandarin L1, half children: a domain shift from
  L2-ARCTIC (adults, six L1s, different sentences and microphones).
- Label: a canonical phone is **mispronounced if its phone accuracy is below
  0.5** (most of the five experts scored it 0, "incorrect or missed"); this is
  the dataset's own cut for listing mispronunciations, and matches L2-ARCTIC's
  substitution/deletion labels. Sensitivity (secondary): accuracy below 1.0.
- Phones: stress digits removed, mapped to the 40-phone inventory; a phone
  outside it drops its utterance (counted).
- Boundaries: Montreal Forced Aligner, `english_us_arpa` acoustic model, with
  a per-utterance pronunciation equal to the canonical phones given by the
  dataset. Utterances whose aligned phone sequence differs from the canonical
  one, or that fail to align, are dropped and counted. Audio resampled to 16 kHz.
- Features: exactly the L2-ARCTIC pipeline (300 ms log-mel window + mask,
  MFCC statistics). Spectrograms normalized with the training statistics.
- Measures: precision, recall, F1 on the mispronounced class; AUC; per-seed
  values and mean +/- SD.
- Expectation, fixed now: the CNN "meets expectations" on new data if its mean
  F1 is above both the baseline's and the always-"mispronounced" F1 on the
  same phones. An absolute drop from L2-ARCTIC F1 is expected because of the
  domain shift and is reported, not used as the criterion.
