# Self-recorded Korean-accented test set: protocol (written 2026-12-07, before any recording)

Suggested in the proposal feedback ("record a small set of Korean-accented speech
as an extra, genuinely new test set"). speechocean762 (Mandarin L1, half children)
is far from the target users; this set is from the target population (Korean L1
adult) but has one speaker and planned rather than natural errors.

## Prompts (fixed now: `results/self_record_prompts.json`, `src/make_prompts.py`)

- 24 ARCTIC sentences with an L2-ARCTIC annotation, 5-10 words, all phones in the
  inventory, first 24 by utterance id among those with at least three words that
  contain a planned substitution and at least two substitution types.
- Planned substitutions, typical for Korean L1: DH->D, TH->S, Z->S, V->B, F->P,
  R->L (R only before a vowel). One per word, three per sentence, distinct types
  first. 72 planned errors (Z 19, DH 17, R 15, F 10, V 6, TH 5).
- Canonical words and phones are those of the sentence's L2-ARCTIC annotation.
  The sentences' text also occurs in L2-ARCTIC training data (all speakers read
  the same ARCTIC prompts); the voice, microphone and recordings are new.

## Recording

- Reader: the author (Korean L1 adult), MacBook microphone, quiet room, mono,
  `tools/record_self.py`. Changed before any usable recording (2026-12-07): audio is
  captured at 48 kHz with PortAudio and resampled to 16 kHz by the feature pipeline,
  because ffmpeg's avfoundation input dropped about 12% of samples (audible crackle);
  the one test recording made that way was deleted.
- Block 1: all 24 sentences read as correctly as possible. Block 2: the same
  sentences with the three planned substitutions each.
- A reading may be redone only for a slip noticed while recording (wrong word,
  cut-off, a planned substitution forgotten or an unplanned one made on purpose),
  before any model has been run. No recording is redone or dropped after scoring.
- Audio is personal data and is not published; prompts, labels and scores are.

## Labels

- Block 1: every phone correct (0). Block 2: the planned phones mispronounced (1),
  all others correct (0).
- Known limits: unplanned accent errors in either block are labelled correct;
  planned errors may be exaggerated relative to natural ones; one speaker.

## Alignment and features

- Montreal Forced Aligner, `english_us_arpa`, with a per-utterance pronunciation
  equal to the canonical phones (as for speechocean762), for both blocks. A
  reading whose aligned sequence differs or that fails to align is dropped and
  counted. Features exactly as for L2-ARCTIC.

## Models and measures (nothing retrained or re-tuned)

- Baseline, `cnn_pt` seeds 0-4, `cnn_aug` seeds 0-4, each with its L2-ARCTIC
  validation threshold; always-"mispronounced" reference.
- Primary: precision, recall, F1 on the mispronounced class over all phones of
  both blocks. Expectation, fixed now: `cnn_aug` meets expectations if its mean
  F1 is above both the baseline's and the always-"mispronounced" F1. The
  L2-ARCTIC Korean speaker's F1 (0.499) is reported as a reference, not a criterion.
- Secondary: AUC; recall per substitution type; false-alarm rate in block 1;
  paired test: for each planned phone aligned in both blocks, whether the
  seed-mean `cnn_aug` score is higher in block 2 than in block 1 (win rate,
  two-sided sign test).
