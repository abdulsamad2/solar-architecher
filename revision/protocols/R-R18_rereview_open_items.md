# R-R18: items left open by the internal re-review (post hoc)

Status: written 2026-11-23, before any of the analyses below was run.
Evidence category: every result is **post hoc**. Category (ii) is the official test; category (iv) is the forward period.
None replaces a frozen verdict (H1–H5).
Data used: only saved predictions, the saved forward ensembles of R-R16, the data manifest and the frozen checkpoints. No model is trained, refitted or re-selected.

## Questions and analyses

1. **Sensitivity to the CRPS tail convention** (re-review R12, pinball).
   - Mean quantile (pinball) loss over the nine levels, which uses no tail assumption.
   - Models: G3″-F, G3, G4, E6-S and E4-B-fit on the test; G3″-F, G4, E6-S and E4-B-fit in the forward period.
   - Reported: whether the ranking equals the CRPS ranking, and the paired day-bootstrap difference G3″-F − comparator.
2. **Gap between test and development days** (R12).
   - For each official test day: the distance in days to the nearest development day.
   - Reported: minimum, median and maximum.
3. **Full lag curve** (R12).
   - Lag analysis on the 10 cloudy test days, with the existing `src/lag_analysis.py` definition: first-differenced series, lags −5 to +20 min.
   - Reported: the mean correlation per lag for the G3″-F median, the direct expert, the calm expert and smart persistence.
4. **Ramp threshold in power units** (R12).
   - On the test ramp samples: the median |ΔP| over 15 min in kW and in % of the 30.1 kW capacity.
   - Also: 0.279 × P_clear(t+15) at the median and at the 10th and 90th percentiles of P_clear.
5. **CPU latency** (R12).
   - The R-C22 batch-1 timing (`src/revision_c22.py`, unchanged steps), run on the CPU.
   - n = 100 timed forecasts per branch after 10 warm-up forecasts, the same random draw (seed 0), members run one after another.
   - G4 uses the same two expert collections as the 15-min branch (G3), so its latency is the 15-min-branch latency; no separate G4 timing.
6. **Gate on one feature on test** (R10).
   - No new computation: `revision/results/posthoc_test_e2.json` (R-E2, post hoc part) already holds the g-only and d-only gates fitted on calibration days and scored on the 60-min-eligible test samples.
   - These are reported in the manuscript.
   - A forward-period single-feature gate is not computed.
7. **Unreported results from R-R16 and R-R17** are copied into the manuscript as they are: forward G3, test twCRPS against G3, all three forward K-range terciles, the reweighted H1 and G3-PV. No recomputation.

Results: `revision/results/r18_open_items.json` and `revision/results/r18_cpu_latency.json`.
Scripts: `src/revision_r18.py` (items 1–4) and `src/revision_r18_cpu_latency.py` (item 5).
