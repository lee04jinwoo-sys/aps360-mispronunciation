# Augmentation and DH/TH experiment: protocol (written 2026-12-06, before any result)

Motivation: progress-report feedback asked to pair augmentation work with a
DH/TH-focused experiment showing whether the CNN can learn those phones from
audio. Pre-training gave +0.012 test F1 (about one seed SD), and on DH/TH both
models sit at the always-"mispronounced" F1 (`results/pretrain_ablation.json`).

## Experiment A: augmentation

Question: does training-time augmentation improve the pre-trained CNN?

- Model, data, optimizer, epochs, early stopping, validation-tuned threshold and
  normalizer: identical to `cnn_pt` (pre-trained encoder). The only change is
  augmentation of each training batch:
  1. random shift of both channels (spectrogram and phone mask together) by an
     integer in [-2, 2] frames, vacated frames filled with the window minimum
     (simulates boundary error of +/-20 ms, relevant to forced alignment);
  2. one frequency mask on the spectrogram channel: width uniform in [0, 8] of
     64 mel bins, set to 0 (the normalized mean);
  3. one time mask on the spectrogram channel: width uniform in [0, 3] frames.
  Validation and test inputs are never augmented. Parameters are fixed here
  and not tuned.
- Seeds 0-4, tag `cnn_aug`.
- Primary rule: augmentation helps if mean test F1 over seeds 0-4 is higher
  than `cnn_pt` (0.4622). Paired wins and Korean (YKWK) F1 are secondary.

## Experiment B: can the CNN hear DH and TH?

Within one expected phone the phone embedding is constant, so any ranking of
mispronounced above correct instances must come from the audio. Measure is
ROC AUC on the test speakers within DH and within TH (threshold-free; 0.5 =
no information from audio).

Models scored:
1. `cnn_pt` (existing checkpoints, seeds 0-4) and `cnn_aug` (Experiment A);
2. a DH/TH specialist: same architecture, pre-trained encoder, fine-tuned only
   on training-speaker DH and TH instances (1,816 + 452), early-stopped on
   validation-speaker DH+TH F1; otherwise the `cnn_pt` recipe. Seeds 0-4, tag
   `cnn_dhth`.

Per model and phone: AUC of each seed, and AUC of the seed-averaged score with
a 95% bootstrap interval (1,000 resamples of test instances, seed 0).

Decision rule for "learns DH (or TH) from audio": the lower bound of that
interval is above 0.5. Reported for each model separately; no model is chosen
after seeing test results. Caveat to state: bootstrap over instances ignores
that the six test speakers are correlated clusters.

Secondary: F1 within each phone at the model's own validation threshold
versus the always-"mispronounced" F1 (DH 0.730, TH 0.613).
