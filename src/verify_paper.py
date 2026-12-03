"""Check the frozen official-test results from the committed predictions (CPU only, no training, no GPU).

What it checks, using only public files and the SKIPP'D download:
  1. SHA-256 of the committed raw outputs against reports/test_raw_output_hashes.json
  2. SHA-256 of every file of the frozen inventory that is present (rebuilt forecast manifest, frozen code and
     parameters; model checkpoints if the Zenodo deposit has been unpacked) against reports/checkpoint_inventory.json
  3. CRPS, RMSE and MAE of every model, and the H1-H3 estimates with their paired day-bootstrap intervals,
     recomputed from experiments/final/test_predictions_v1.npz and the SKIPP'D test labels, compared with
     reports/test_results.json

The scored run itself (src.final_eval.run_test) is one-shot and guarded; this script never calls it and writes nothing.

Usage (repository root, after downloading SKIPP'D into data/raw/ and running `python -m src.skippd`):
    python -m src.verify_paper
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from src.baselines import official_persistence
from src.clear_sky import ClearSkyPV
from src.final_eval import H5, MAN, day_bootstrap, score
from src.metrics import crps_quantile_interp
from src.skippd import SUNNY_DATES, SkippdForecastDataset

PRED = Path("experiments/final/test_predictions_v1.npz")
RES = Path("reports/test_results.json")
LEVELS = np.array([.05, .1, .2, .3, .5, .7, .8, .9, .95])
TOL = 1e-6  # kW


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def main() -> int:
    ok = True
    print("1) committed raw outputs")
    rec = json.loads(Path("reports/test_raw_output_hashes.json").read_text())
    for f, h in rec.items():
        p = PRED if f.endswith(".npz") else Path("reports") / f
        good = sha256(p) == h.upper()
        ok &= good
        print(f"   {'OK  ' if good else 'FAIL'} {p}")

    print("2) frozen file inventory (reports/checkpoint_inventory.json, hashed before the test was scored)")
    inv = json.loads(Path("reports/checkpoint_inventory.json").read_text())["files"]
    present = {p: h for p, h in inv.items() if Path(p).exists()}
    bad = [p for p, h in present.items() if sha256(p) != h.upper()]
    ok &= not bad and MAN in present
    print(f"   {len(present)} of {len(inv)} files present, {len(present) - len(bad)} match their frozen SHA-256"
          f"{'' if MAN in present else '; forecast manifest missing: run python -m src.skippd'}")
    for p in bad:
        print(f"   FAIL {p}")
    if len(present) < len(inv):
        print("   (model checkpoints are not in git; download the Zenodo deposit to check them as well)")

    print("3) scores and hypotheses recomputed from the committed predictions")
    z = np.load(PRED)
    ds = SkippdForecastDataset(H5, MAN, "test", preload=False)
    assert np.array_equal(z["sample_ids"], ds.sample_ids), "sample order differs from the committed predictions"
    m = np.load(MAN)
    sel = m["hdf5_group"] == 1
    rec_t = m["times_us"][sel][np.argsort(m["hdf5_row"][sel])].astype("datetime64[us]")
    pv = ds.pv.numpy().astype(float)
    y = pv[ds.target_rows]
    day = ds.day.astype(str)
    sunny = np.array([np.datetime64(d).astype(object) in SUNNY_DATES for d in day])
    rd = json.loads(Path("reports/test_ramp_definition_frozen.json").read_text())
    k = pv / np.maximum(ClearSkyPV(rd["anchor_coef"])(rec_t), 1.0)
    ramp = np.abs(k[ds.target_rows] - k[ds.hist_rows[:, -1]]) >= rd["tau_test"]
    masks = {"overall": np.ones(len(y), bool), "sunny": sunny, "cloudy": ~sunny, "ramp": ramp, "non-ramp": ~ramp}
    pers = official_persistence(ds.origin_time.astype(object), pv[ds.hist_rows[:, -1]])
    ref = json.loads(RES.read_text())

    q = {mm: z[f"q|{mm}"] for mm in ("G3''-F", "E4-B-fit", "E6-S", "G4")}
    q["persistence"] = np.repeat(pers[:, None], 9, 1)
    q["SUNSET port"] = np.repeat(z["sunset"].astype(float)[:, None], 9, 1)
    dmax = 0.0
    print(f"   {'model':<14}{'CRPS':>8}{'RMSE':>8}{'MAE':>8}   (kW, all {len(y)} forecasts)")
    for mm, qq in q.items():
        s = score(qq, y, LEVELS, masks)
        for g in masks:
            for key in ("crps_kw", "rmse_median_kw", "mae_median_kw"):
                dmax = max(dmax, abs(s[g][key] - ref["scores"][mm][g][key]))
        print(f"   {mm:<14}{s['overall']['crps_kw']:8.3f}{s['overall']['rmse_median_kw']:8.3f}{s['overall']['mae_median_kw']:8.3f}")

    c = {mm: crps_quantile_interp(q[mm], y, LEVELS) for mm in ("G3''-F", "E4-B-fit")}
    c["persistence"] = np.abs(pers - y)
    hyp = {
        "H1 overall CRPS G3''-F - E4-B-fit": day_bootstrap(c["G3''-F"] - c["E4-B-fit"], day, sunny),
        "H2 overall CRPS G3''-F - persistence": day_bootstrap(c["G3''-F"] - c["persistence"], day, sunny),
        "H2 cloudy CRPS G3''-F - persistence": day_bootstrap(c["G3''-F"][~sunny] - c["persistence"][~sunny], day[~sunny],
                                                             sunny[~sunny]),
        "H3 ramp CRPS G3''-F - E4-B-fit (non-inferiority margin 0.02)": day_bootstrap(
            c["G3''-F"][ramp] - c["E4-B-fit"][ramp], day[ramp], sunny[ramp]),
    }
    for name, v in hyp.items():
        r = ref["hypotheses"][name]
        r = r if isinstance(r, list) else [r.get(x) for x in ("estimate", "lo", "hi")]
        dmax = max(dmax, *(abs(a - b) for a, b in zip(v, r)))
        print(f"   {name}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    good = dmax <= TOL
    ok &= good
    print(f"   {'OK  ' if good else 'FAIL'} largest difference from reports/test_results.json: {dmax:.2e} kW")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
