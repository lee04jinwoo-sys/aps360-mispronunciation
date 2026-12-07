# Per-phone decision thresholds: protocol (written 2026-12-07, before any result)

Motivation: a post-hoc breakdown of the final model's test false alarms (not
committed as a result) showed that high-error phones (DH, Z) are flagged almost
always while false alarms are spread over low-error phones (R, IH, L, AH). One
global threshold cannot fit both. This experiment changes only the decision
rule; no model is retrained.

## Method

- Models: `cnn_aug` seeds 0-4, each handled separately.
- Thresholds are chosen on the validation speakers only:
  1. Start from the model's global validation threshold (`threshold_from_val`).
  2. A phone gets its own threshold only if the validation set has at least
     20 mispronounced and 20 correct instances of it; other phones keep the
     global threshold.
  3. Candidates per eligible phone: the global threshold and the 0, 2.5, ...,
     100% quantiles of that phone's validation scores (41 quantiles).
  4. Coordinate ascent on **overall** validation F1 (not per-phone F1):
     phones in inventory order, each set to the candidate that maximizes overall
     F1 with the others fixed (ties keep the current value); 3 passes.
- Test speakers are scored once with the resulting thresholds.

## Rules

- Primary: per-phone thresholds help if mean test F1 over seeds 0-4 is higher
  than with the global threshold (0.4741).
- Secondary: paired wins over seeds, precision and recall, Korean (YKWK) F1,
  and speechocean762 F1 with the same thresholds (no re-tuning on it).
- Whatever the outcome, the report's main model and numbers are not replaced
  silently: if adopted, both rows are shown.
