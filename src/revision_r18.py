"""R-R18 items 1-4: open items of the internal re-review (post hoc; CPU only).

Protocol: revision/protocols/R-R18_rereview_open_items.md (written before running).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.baselines import official_persistence
from src.clear_sky import ClearSkyPV
from src.lag_analysis import LAGS
from src.revision_common import LEVELS, MAN, day_bootstrap, frozen_test_predictions, save, test_context
from src.revision_r16_panel import gate_from_members, members

CAP = 30.1
RD = json.loads(Path("reports/test_ramp_definition_frozen.json").read_text())
FWD = Path("experiments/R_E3/forward_ensembles_r16.npz")


def pinball(q, y):
    """Mean quantile loss over the nine levels (no tail convention), per sample."""
    e = y[:, None] - q
    return np.maximum(LEVELS * e, (LEVELS - 1) * e).mean(1)


def lag_corr(t_min, f, y):
    """Correlation of first-differenced forecast and observation per lag (lag_analysis.best_lag definition)."""
    n = t_min.max() - t_min.min() + 1
    F, Y = np.full(n, np.nan), np.full(n, np.nan)
    F[t_min - t_min.min()], Y[t_min - t_min.min()] = f, y
    dF, dY = np.diff(F), np.diff(Y)
    out = {}
    for L in LAGS:
        a, b = (dF[L:], dY[:len(dY) - L]) if L >= 0 else (dF[:L], dY[-L:])
        m = np.isfinite(a) & np.isfinite(b)
        out[int(L)] = float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 30 else float("nan")
    return out


def main():
    c = test_context()
    y, day, sunny, ds, masks = c["y"], c["day"], c["sunny"], c["ds"], c["masks"]
    q = frozen_test_predictions(c["sample_ids"])
    q["G3"] = gate_from_members("G3", members("E4-B-fit"), members("E6-S"))
    res = {"protocol": "revision/protocols/R-R18_rereview_open_items.md", "label": "POST HOC (category ii test; iv forward)"}

    # 1) pinball loss, test
    models = ("G3''-F", "G3", "G4", "E6-S", "E4-B-fit")
    pb = {m: pinball(q[m], y) for m in models}
    res["pinball_test_kw"] = {m: float(v.mean()) for m, v in pb.items()}
    res["pinball_test_rank"] = sorted(models, key=lambda m: pb[m].mean())
    res["pinball_test_diff"] = {f"G3''-F - {m}": day_bootstrap(pb["G3''-F"] - pb[m], day, sunny) for m in models[1:]}
    if FWD.exists():
        f = np.load(FWD)
        fy, fday, fsun = f["y"], f["day"], f["sunny"].astype(bool)
        fm = ("G3''-F", "G4", "E6-S", "E4-B-fit")
        fpb = {m: pinball(f[f"q|{m}"], fy) for m in fm}
        res["pinball_forward_kw"] = {m: float(v.mean()) for m, v in fpb.items()}
        res["pinball_forward_rank"] = sorted(fm, key=lambda m: fpb[m].mean())
        res["pinball_forward_diff"] = {f"G3''-F - {m}": day_bootstrap(fpb["G3''-F"] - fpb[m], fday, fsun) for m in fm[1:]}

    # 2) gap between test days and development days
    man = np.load(MAN)
    t_all = man["times_us"].astype("datetime64[us]")
    grp = man["hdf5_group"]
    dev_days = np.unique(t_all[grp == 0].astype("datetime64[D]"))
    test_days = np.unique(t_all[grp == 1].astype("datetime64[D]"))
    gaps = {str(d): int(np.min(np.abs((dev_days - d).astype(int)))) for d in test_days}
    res["test_dev_day_gap_days"] = {"per_test_day": gaps, "min": min(gaps.values()), "median": float(np.median(list(gaps.values()))),
                                    "max": max(gaps.values()), "n_test_days": len(test_days), "n_dev_days": len(dev_days)}

    # 3) full lag curve, cloudy test days
    pv = c["pv"]
    pers = official_persistence(ds.origin_time.astype(object), pv[ds.hist_rows[:, -1]])
    series = {"G3''-F": q["G3''-F"][:, 4], "E4-B-fit": q["E4-B-fit"][:, 4], "E6-S": q["E6-S"][:, 4], "smart persistence": pers}
    t = ds.target_time.astype("datetime64[m]")
    curves = {k: [] for k in series}
    for d in np.unique(day[~sunny]):
        s = day == d
        tm = (t[s] - t[s].astype("datetime64[D]")).astype("timedelta64[m]").astype(int)
        o_ = np.argsort(tm)
        for k, v in series.items():
            curves[k].append(lag_corr(tm[o_], v[s][o_], y[s][o_]))
    res["lag_curve_cloudy_test"] = {k: {str(L): float(np.nanmean([cv[int(L)] for cv in v])) for L in LAGS} for k, v in curves.items()}
    res["lag_curve_best_lag_min"] = {k: int(max(LAGS, key=lambda L: res["lag_curve_cloudy_test"][k][str(L)])) for k in series}
    res["lag_curve_n_days"] = int(len(np.unique(day[~sunny])))

    # 4) ramp threshold in power units
    pc_t = np.maximum(ClearSkyPV(RD["anchor_coef"])(c["rec_t"])[ds.target_rows], 1.0)
    p_now = pv[ds.hist_rows[:, -1]]
    r = masks["ramp"]
    dp = np.abs(y - p_now)[r]
    thr = RD["tau_test"] * pc_t
    res["ramp_threshold_power"] = {
        "tau_K": RD["tau_test"], "n_ramp": int(r.sum()),
        "abs_dP_ramp_kw": {"median": float(np.median(dp)), "p10": float(np.percentile(dp, 10)), "p90": float(np.percentile(dp, 90))},
        "abs_dP_ramp_pct_capacity_median": 100 * float(np.median(dp)) / CAP,
        "threshold_kw_at_pclear": {"p10": float(np.percentile(thr, 10)), "median": float(np.median(thr)), "p90": float(np.percentile(thr, 90))},
        "threshold_pct_capacity_at_pclear_median": 100 * float(np.median(thr)) / CAP,
        "threshold_kw_at_pclear_ramp_samples_median": float(np.median(thr[r])),
    }
    p = save("r18_open_items.json", res)
    print("saved", p)
    print(json.dumps({k: res[k] for k in ("pinball_test_kw", "pinball_test_rank", "test_dev_day_gap_days", "lag_curve_best_lag_min",
                                          "ramp_threshold_power")}, indent=1, default=float)[:4000])
    if "pinball_forward_kw" in res:
        print(json.dumps({k: res[k] for k in ("pinball_forward_kw", "pinball_forward_rank")}, indent=1))


if __name__ == "__main__":
    main()
