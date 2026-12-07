# Threshold recalibration on new data: protocol (written 2026-12-07, before any result)

Secondary analysis of Experiment D (`results/new_data_protocol.md`). The primary
new-data result (every model with its L2-ARCTIC threshold, nothing tuned on
speechocean762) stays as reported. Its AUC (0.686 for `cnn_aug`) is
threshold-free; its F1 (0.095) depends on a threshold chosen where 25% of phones
are wrong, while speechocean762 has 2.9%. This analysis asks how much of the low
F1 is a threshold mismatch that a few local speakers can fix. No model is
retrained; scores are the same as in Experiment D.

## Method

- Models: baseline (MFCC + logistic regression) and `cnn_aug` seeds 0-4.
- Data: the 43,240 kept phones of 125 speakers in `data/cache/speechocean_test.npz`,
  primary label (phone accuracy < 0.5).
- Splits: 20 random speaker splits (numpy `default_rng(split_index)`, 0-19),
  each stratified by child/adult: half of the children and half of the adults
  (rounded down) form the calibration pool, the rest the evaluation speakers.
  No speaker is in both.
- Recalibrated threshold: the F1-maximizing threshold on the calibration
  speakers (`metrics.best_threshold`, the rule used for the L2-ARCTIC validation
  threshold).
- Calibration size: the whole pool (primary), and 5 and 10 speakers taken
  from the start of the shuffled pool (secondary, "a few local speakers").
- On the evaluation speakers of each split, report F1, precision and recall with
  (a) the original L2-ARCTIC threshold, (b) the recalibrated threshold, and
  (c) the oracle threshold chosen on the evaluation speakers themselves (an upper
  bound for any single threshold, not a usable result).

## Rules

- Primary: recalibration helps `cnn_aug` if its F1 with (b), averaged over
  seeds 0-4 and the 20 splits, is higher than with (a) on the same speakers.
- Gap closed: ((b) - (a)) / ((c) - (a)), from the averaged F1 values.
- Secondary: the same for the baseline; whether `cnn_aug` (b) is above baseline
  (b); the always-"mispronounced" F1 on the evaluation speakers; the 5- and
  10-speaker calibration results.
- The original Experiment D numbers are not replaced in the report; if used,
  this appears as a separate secondary result.
