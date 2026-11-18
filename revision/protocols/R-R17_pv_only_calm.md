# R-R17: does the calm-condition expert need sky images? PV-only arms trained to convergence (post hoc)

Status: written 2026-11-19, before any of the arms below was trained.
Evidence category: every result is **post hoc**. Development out-of-fold = category (iii); official test = (ii); forward period = (iv).
None replaces a frozen verdict (H1–H5).

## Questions
1. The H1 gain of G3″-F over the direct expert E4-B-fit comes mostly (81%, R-R16) from adding the calm-condition expert E6-S.
   Is that part of the gain still there when the calm expert sees **no images** (PV/K history only)?
2. The PV-only arms of R-E1 (P15, P60) stopped at the epoch cap in 28 of 30 runs.
   Do the R-E1 conclusions change when the PV-only arms are trained until early stopping?

## New arms
All use `src/train.py` unchanged, `--target csi --input csi --encoder pv_gru`, and the R-E1 recipe:
AdamW lr 1e-4, wd 1e-4, batch 128, cosine, EMA 0.999, clip 1.0, patience 5 on validation CRPS.

| Arm | Head | Window | Epoch cap | Image counterpart | Runs |
|---|---|---|---|---|---|
| PS15 | event mixture (as E6-S), 2 components | 15-min | 15 (matched to E6-S) | E6-S | dev, forward |
| PS15-L | event mixture | 15-min | 60 | E6-S | dev, forward |
| P15-L | non-crossing quantile | 15-min | 60 | E4-B-fit | dev, forward |
| P60-L | non-crossing quantile | E8 H60 | 60 | A2 | dev |

- Development: blocked folds `folds_blocked5_v1.json`, `--calib-holdout`, seeds 42/123/456 (15 members). Event arms use `--frozen-thresholds reports/phase6_frozen_thresholds.json`, as E6-S did.
- Forward: `revision/manifests/folds_forward_v1.json`, fold 0, seeds 42/123/456/789/1011, the same arguments as the R-E3 counterparts (R-E3 E6-S: no hold-out, threshold from fit days).
- The epoch cap of 60 is chosen so that early stopping, not the cap, ends training. Any run that still reaches 60 is reported.

## Blends (gate refitted with the frozen procedure; no other change)
`src/gate7b.select_and_fit` with features (g, d): λ on a chronological half split, then refit on all calibration samples.
Development and test use each member's own calibration days. The forward period uses the selection period, as R-E3 did.

- **G3″-F/pvcalm**: G3″-F with PS15-L in place of E6-S. A2 + PS15-L where the 60-min history exists, E4-B-fit + PS15-L otherwise.
- **G3/pvcalm**: E4-B-fit + PS15-L. This is the counterpart of G3 used in the R-R16 attribution.
- **G3-PV**: P15-L + PS15-L. A blend with no images at all.

## Comparisons
Primary metric: CRPS (kW). Paired day bootstrap with the frozen routine. Strata: overall, sunny, cloudy, ramp, non-ramp.
On test and forward, the threshold-weighted CRPS of R-R16 is reported as well.

1. PS15-L − E6-S and PS15 − E6-S (dev per seed; test 15-member ensembles; forward 5-seed ensembles).
2. G3″-F/pvcalm − G3″-F and G3/pvcalm − G3 (test, forward). Question 1 is answered by these.
3. G3-PV − G3″-F, G3-PV − G4, G3-PV − E4-B-fit (test, forward).
4. P15-L − E4-B-fit, P60-L − A2, P15-L − P15, P60-L − P60 (dev per seed; test). Question 2 is answered by these.
5. Convergence: best epoch and epochs run for every member.

## Interpretation rule (fixed now)
Q1 is decided on the official test (ii), by G3″-F/pvcalm − G3″-F overall. The forward period (iv) is the replication.
- CI covering 0 and |estimate| < 0.02 kW: the calm-expert share of the gain is attributed to PV history and the change-of-index formulation, not to images. The paper then limits the image claim to the 60-min ramp expert.
- CI above 0: images add to the calm expert as well. Reported with the size of the effect.
- CI below 0: the PV-only calm expert is better. Reported as such.

Q2: the R-E1 sentence on PV-only arms is replaced by the converged numbers, whichever way they fall.

Results: `revision/results/r17_pv_only_calm.json`.
Scripts: `scripts/r17_train_queue.ps1` (training) and `src/revision_r17.py` (inference, blends, comparisons).

## Addendum (2026-11-19, written after the results; the text above is unchanged)
- Question 2 above says the R-E1 PV-only arms "stopped at the epoch cap in 28 of 30 runs". Recounted from the summaries: all 30 runs reached the 15-epoch cap, and 26 of them had their best validation CRPS in the last epoch.
- "Any run that still reaches 60 is reported" is implemented as epochs run = cap (training ended by the cap, not by early stopping): `convergence.n_runs_reaching_cap` in the results. 39 of the 55 runs with the 60-epoch cap reached it (development PS15-L 6/15, P15-L 12/15, P60-L 14/15; forward PS15-L 3/5, P15-L 4/5). The PV-only arms may therefore not be fully converged.
- Q1 verdict by the rule above: CI above 0 on the official test (G3''-F/pvcalm - G3''-F = +0.027 [+0.005, +0.054] kW), replicated in the forward period (+0.028 [+0.021, +0.034] kW).