# Evaluation methodology

## Verification (1:1)

Given genuine and impostor score lists (`evaluate_verification`):

- **FAR** (false accept rate): impostor pairs at/above threshold.
- **FRR** (false reject rate): genuine pairs below threshold.
- **ROC**: TAR (= 1 − FRR) vs FAR across thresholds (`roc_curve`).
- **AUC**: exact Mann–Whitney statistic, P(genuine > impostor) + ½·P(tie).
- **EER**: threshold minimising |FAR − FRR|, probing score midpoints so the
  crossing is not missed (`eer`).
- **Threshold for target FAR**: lowest threshold meeting an operating
  requirement such as FAR ≤ 0.001 (`threshold_for_far`) — the way real
  systems are usually specified.
- **Calibration bins**: observed genuine rate per score band; a well
  calibrated score means what it says.

## Identification (1:N)

- **Rank-1 / rank-k accuracy** and the **CMC curve** (`cmc_curve`): the
  fraction of probes whose true identity appears within the top k.
- Open-set behaviour is represented by the threshold + margin policy:
  a probe is only "identified" if the best score clears the
  (quality-adjusted) threshold and beats the runner-up by the margin.

## Running it

```bash
PYTHONPATH=src python3 -m face_toolkit evaluate --identities 40 --pairs 10 --noise 0.12
```

Try `--noise 0.2` to watch EER degrade and the EER threshold move; that
sensitivity is the point of the harness. All numbers describe the synthetic
distribution only (see [synthetic-data.md](synthetic-data.md)).
