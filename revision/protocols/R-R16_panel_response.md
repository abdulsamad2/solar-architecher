# R-R16: analyses requested by the internal review panel (post hoc)

Status: written 2026-11-19, before any of the analyses below was run.
Evidence category: every result is **post hoc**. Category (ii) is the official test; category (iv) is the forward period.
None replaces a frozen verdict (H1–H5).
Data used: only saved predictions and existing checkpoints. No model is trained or refitted.
The forward ensembles are re-created by inference with the existing R-E3 checkpoints and gates, through the R-E3 code path, unchanged.

## Questions and analyses

1. **Proper ramp comparison** (panel C1 / M1).
   - Threshold-weighted CRPS (twCRPS), with weight w(z) = 1 where the forecast value z implies a clear-sky-index change of at least τ: |z / P_clear(t+15) − K(t)| ≥ τ. This is the frozen ramp threshold, used as a weight on the forecast scale, not as a selection of outcomes.
   - Computed by numerical integration of (F(z) − 1{y ≤ z})² w(z) on the piecewise-linear quantile function with constant tails, the same convention as the CRPS. Check: with w ≡ 1 it must reproduce the CRPS to within 1e-3 kW.
   - Comparisons: G3″-F against G4, E6-S, E4-B-fit and G3. Paired day bootstrap (frozen routine).
2. **Strata known at issue time** (C1 / M1).
   - CRPS differences by terciles of (a) the calm expert's implied ramp probability g, and (b) the past 15-min variability of K, measured as max − min of K over the 16 history records.
   - Raw 5–95% interval width on outcome-ramp and outcome-non-ramp samples, as a description of hedging.
3. **Attribution** (R2).
   - G3, the two-feature 15-min gate on E4-B-fit and E6-S, is applied to every test sample from the saved test members and the frozen G3 gate parameters.
   - Check first: rebuilding G4 the same way must reproduce the frozen G4 quantiles to within 1e-6 kW.
   - Decomposition of the H1 difference: (G3 − E4-B-fit) + (G3″-F − G3).
4. **Inference for H1** (R4).
   - Exact sign-flip randomisation test on the 20 paired day means.
   - Bootstrap CI of the relative CRPS reduction (ratio of sums).
   - H1 difference reweighted to the ramp prevalence of the forward period and of the development data.
   - Break-even ramp share against G4 (stratum differences).
5. **Calibration** (R5).
   - Re-create the frozen calibrated test intervals with the frozen code (must reproduce the reported 90% coverage 0.935).
   - Weighted interval score (WIS: median plus the 50/80/90% intervals) of raw and calibrated forecasts.
   - Day-bootstrap CIs of coverage.
   - Coverage by tercile of the issue-time g.
   - One-sided coverage of the lower 5% bound on falling ramps.
6. **Verification guidance** (R7).
   - Reliability of all nine quantile levels (observed frequency of y ≤ q_τ).
   - CRPS normalised by 30.1 kW.
   - CRPS skill against a probabilistic persistence reference: the empirical development-period distribution of ΔK in ten K(t) bins, added to K(t) and scaled by P_clear(t+15).
7. The **forward period** repeats items 1–3 and 5 where the saved ensembles allow.

Results: `revision/results/r16_panel_response.json`.
Scripts: `src/revision_r16_dump_forward.py` (forward inference dump) and `src/revision_r16_panel.py` (all analyses, CPU).
