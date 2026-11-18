"""R-R16: analyses requested by the internal review panel (post hoc; CPU only).

Protocol: revision/protocols/R-R16_panel_response.md. Every number is post hoc (category ii on the official test,
category iv on the forward period); none replaces a frozen verdict.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.baselines import official_persistence
from src.cal2 import ALPHA, interval_score
from src.calibrate import base_interval
from src.clear_sky import ClearSkyPV
from src.final_eval import gate_params, blend, nearest_init, rolling_conformal_daily
from src.metrics import crps_quantile_interp
from src.revision_common import H5, LEVELS, MAN, day_bootstrap, frozen_test_predictions, save, test_context
from src.skippd import SkippdForecastDataset

CAP = 30.1
RD = json.loads(Path("reports/test_ramp_definition_frozen.json").read_text())
TAU_FOLD = json.loads(Path("reports/phase6_frozen_thresholds.json").read_text())
FWD = Path("experiments/R_E3/forward_ensembles_r16.npz")


# ---------------------------------------------------------------- scores
def tw_crps(q, y, pc_t, k_now, tau, weighted=True, n_grid=800):
    """Threshold-weighted CRPS on the piecewise-linear quantile function with constant tails (CRPS convention).

    w(z) = 1 where the forecast value z implies |z / P_clear(t+15) - K(t)| >= tau, else 0 (weighted=False: w = 1).
    """
    out = np.empty(len(y))
    for i in range(len(y)):
        qi = np.maximum.accumulate(q[i])
        lo, hi = min(qi[0], y[i]), max(qi[-1], y[i])
        pad = 0.05 * (hi - lo) + 1e-3
        z = np.linspace(lo - pad, hi + pad, n_grid)
        F = np.interp(z, qi, LEVELS, left=0.0, right=1.0)
        F[z < qi[0]] = 0.0
        F[z >= qi[-1]] = 1.0
        g = (F - (y[i] <= z)) ** 2
        if weighted:
            g = g * (np.abs(z / pc_t[i] - k_now[i]) >= tau)
        out[i] = np.trapezoid(g, z)
    return out


def wis(med, ints, y):
    """Weighted interval score (Bracher et al.): median + central intervals {name: (lo, hi)}; alpha_k / 2 weights."""
    tot = 0.5 * np.abs(y - med)
    for nm, (lo, hi) in ints.items():
        a = ALPHA[nm]
        tot = tot + (a / 2) * interval_score(lo, hi, y, a)
    return tot / (len(ints) + 0.5)


# ---------------------------------------------------------------- statistics
def sign_flip(diff, day):
    """Exact two-sided sign-flip test on per-day sums (H0: per-day difference symmetric about 0)."""
    days, inv = np.unique(day, return_inverse=True)
    s = np.bincount(inv, weights=diff)
    n = len(s)
    obs = abs(s.sum())
    count = 0
    for start in range(0, 2 ** n, 1 << 16):
        b = np.arange(start, min(start + (1 << 16), 2 ** n))
        signs = 1 - 2 * ((b[:, None] >> np.arange(n)) & 1)
        count += int((np.abs(signs @ s) >= obs - 1e-12).sum())
    return {"n_days": n, "days_negative": int((s < 0).sum()), "p_two_sided": count / 2 ** n}


def ratio_bootstrap(num, den, day, sunny, n_boot=10_000, seed=20261022):
    """Stratified day bootstrap of sum(num)/sum(den) - 1 (relative CRPS change)."""
    days, inv = np.unique(day, return_inverse=True)
    sn, sd = np.bincount(inv, weights=num), np.bincount(inv, weights=den)
    sun = np.zeros(len(days), bool)
    sun[inv] = sunny
    groups = [np.flatnonzero(sun), np.flatnonzero(~sun)]
    rng = np.random.default_rng(seed)
    b = np.empty(n_boot)
    for i in range(n_boot):
        ii = np.concatenate([rng.choice(g, len(g)) for g in groups if len(g)])
        b[i] = sn[ii].sum() / sd[ii].sum() - 1
    return float(sn.sum() / sd.sum() - 1), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def boot(d, day, sunny, m=None):
    m = np.ones(len(d), bool) if m is None else m
    return day_bootstrap(d[m], day[m], sunny[m]) if m.any() else None


def terciles(x):
    e = np.quantile(x, [1 / 3, 2 / 3])
    return {"low": x <= e[0], "mid": (x > e[0]) & (x <= e[1]), "high": x > e[1]}, [float(v) for v in e]


# ---------------------------------------------------------------- inputs
def members(name):
    d = np.load(f"experiments/R_posthoc/test_members_{name}.npz")
    return d


def member_dict(d, j):
    return {"pred_q": d["pred_q"][j], "pclear_target_kw": d["pclear_target_kw"][j], "pclear_now_kw": d["pclear_now_kw"][j],
            "pv_now_kw": d["pv_now_kw"], "quantile_levels": LEVELS}


def gate_from_members(name, e4, e6):
    acc = []
    for j, (s, k) in enumerate(e4["members"]):
        assert tuple(e6["members"][j]) == (s, k)
        tau = TAU_FOLD[str(int(k))]["training_labels_fit_days"]
        acc.append(blend(member_dict(e4, j), member_dict(e6, j), gate_params(name, int(s), int(k)), tau))
    return np.mean(acc, 0)


def dev_dk_reference(anchor):
    """Development-period distribution of dK (15 min) in ten K(t) bins: probabilistic clear-sky-index persistence."""
    ds = SkippdForecastDataset(H5, MAN, "dev", preload=False)
    m = np.load(MAN)
    sel = m["hdf5_group"] == 0
    rec_t = m["times_us"][sel][np.argsort(m["hdf5_row"][sel])].astype("datetime64[us]")
    pv = ds.pv.numpy().astype(float)
    k = pv / np.maximum(anchor(rec_t), 1.0)
    kn, dk = k[ds.hist_rows[:, -1]], k[ds.target_rows] - k[ds.hist_rows[:, -1]]
    edges = np.quantile(kn, np.linspace(0, 1, 11))
    b = np.clip(np.searchsorted(edges, kn, side="right") - 1, 0, 9)
    tab = np.stack([np.quantile(dk[b == i], LEVELS) for i in range(10)])
    return {"edges": edges, "dk_q": tab, "ramp_share": float(np.mean(np.abs(dk) >= RD["tau_test"])), "n": int(len(dk))}


def prob_persistence(ref, k_now, pc_t):
    b = np.clip(np.searchsorted(ref["edges"], k_now, side="right") - 1, 0, 9)
    return np.maximum((k_now[:, None] + ref["dk_q"][b]), 0) * pc_t[:, None]


# ---------------------------------------------------------------- main
def main():
    c = test_context()
    y, day, sunny, masks, ds = c["y"], c["day"], c["sunny"], c["masks"], c["ds"]
    anchor = ClearSkyPV(RD["anchor_coef"])
    pc_t = np.maximum(anchor(c["rec_t"])[ds.target_rows], 1.0)
    k_now, tau = c["k_now"], RD["tau_test"]
    q = frozen_test_predictions(c["sample_ids"])
    e4, e6 = members("E4-B-fit"), members("E6-S")
    assert np.array_equal(e4["sample_ids"], c["sample_ids"]) and np.array_equal(e6["sample_ids"], c["sample_ids"])
    res = {"protocol": "revision/protocols/R-R16_panel_response.md", "label": "POST HOC (category ii test; iv forward)"}

    # 3) attribution: G4 rebuild check, then G3 on every sample
    g4 = gate_from_members("G4", e4, e6)
    err = float(np.abs(g4 - q["G4"]).max())
    res["check_G4_rebuild_max_abs_kw"] = err
    assert err < 1e-6, f"STOP: G4 rebuild differs ({err})"
    q["G3"] = gate_from_members("G3", e4, e6)
    models = ("G3''-F", "G3", "G4", "E6-S", "E4-B-fit")
    crps = {m: crps_quantile_interp(q[m], y, LEVELS) for m in models}
    pers = official_persistence(ds.origin_time.astype(object), c["pv"][ds.hist_rows[:, -1]])
    crps["persistence"] = np.abs(pers - y)
    ref = dev_dk_reference(anchor)
    q["prob. persistence"] = prob_persistence(ref, k_now, pc_t)
    crps["prob. persistence"] = crps_quantile_interp(q["prob. persistence"], y, LEVELS)
    res["crps_kw"] = {m: {g: float(v[masks[g]].mean()) for g in ("overall", "sunny", "cloudy", "ramp", "non-ramp")} for m, v in crps.items()}
    res["crps_normalised_pct_capacity"] = {m: 100 * float(v.mean()) / CAP for m, v in crps.items()}
    res["crps_skill_vs_prob_persistence"] = {m: 1 - float(crps[m].mean() / crps["prob. persistence"].mean()) for m in models}
    res["dev_reference"] = {"n": ref["n"], "dev_ramp_share": ref["ramp_share"]}
    d = lambda a, b: crps[a] - crps[b]
    res["attribution"] = {
        "H1 total (G3''-F - E4-B-fit)": boot(d("G3''-F", "E4-B-fit"), day, sunny),
        "adding E6-S under the 2-feature gate (G3 - E4-B-fit)": boot(d("G3", "E4-B-fit"), day, sunny),
        "routing to the 60-min expert (G3''-F - G3)": boot(d("G3''-F", "G3"), day, sunny),
        "G3 - G4 (2 vs 4 gate features)": boot(d("G3", "G4"), day, sunny),
        "G3''-F - G3 by stratum": {g: boot(d("G3''-F", "G3"), day, sunny, masks[g]) for g in ("sunny", "cloudy", "ramp", "non-ramp")},
    }

    # 4) inference for H1
    h1 = d("G3''-F", "E4-B-fit")
    res["H1_inference"] = {"sign_flip": sign_flip(h1, day),
                           "relative_change_ci": ratio_bootstrap(crps["G3''-F"], crps["E4-B-fit"], day, sunny),
                           "per_day": {dd: float(h1[day == dd].mean()) for dd in np.unique(day)}}
    strata = {comp: {g: float(d("G3''-F", comp)[masks[g]].mean()) for g in ("ramp", "non-ramp")} for comp in ("E4-B-fit", "G4", "E6-S", "G3")}
    fwd_share = None
    if FWD.exists():
        f = np.load(FWD)
        fwd_share = float(np.mean(np.abs(f["k_tgt"] - f["k_now"]) >= float(f["tau"])))
    res["prevalence"] = {"test_ramp_share": float(masks["ramp"].mean()), "dev_ramp_share": ref["ramp_share"], "forward_ramp_share": fwd_share,
                         "reweighted": {comp: {nm: (p * s["ramp"] + (1 - p) * s["non-ramp"]) for nm, p in
                                               (("dev", ref["ramp_share"]), ("forward", fwd_share)) if p is not None} for comp, s in strata.items()},
                         "break_even_ramp_share": {comp: (s["non-ramp"] / (s["non-ramp"] - s["ramp"]) if s["non-ramp"] > 0 > s["ramp"] else None)
                                                   for comp, s in strata.items()}}

    # 1) threshold-weighted CRPS and 2) issue-time strata
    tw = {m: tw_crps(q[m], y, pc_t, k_now, tau) for m in models}
    chk = tw_crps(q["G3''-F"], y, pc_t, k_now, tau, weighted=False)
    res["check_twcrps_unweighted_vs_crps_kw"] = float(np.abs(chk.mean() - crps["G3''-F"].mean()))
    res["twcrps_kw"] = {m: float(v.mean()) for m, v in tw.items()}
    res["twcrps_diff"] = {f"G3''-F - {comp}": boot(tw["G3''-F"] - tw[comp], day, sunny) for comp in ("G4", "E6-S", "E4-B-fit", "G3")}
    g = e6["p_abs_change_ge_tau"].mean(0)
    kh = c["pv"][ds.hist_rows] / np.maximum(anchor(c["rec_t"])[ds.hist_rows], 1.0)
    var15 = kh.max(1) - kh.min(1)
    res["issue_time_strata"] = {}
    for nm, x in (("g (calm-expert ramp probability)", g), ("past 15-min K range", var15)):
        t3, edges = terciles(x)
        res["issue_time_strata"][nm] = {"edges": edges, "ramp_share": {k_: float(masks["ramp"][v].mean()) for k_, v in t3.items()},
                                         **{f"G3''-F - {comp}": {k_: boot(d("G3''-F", comp), day, sunny, v) for k_, v in t3.items()}
                                            for comp in ("G4", "E6-S", "E4-B-fit")}}
    w90 = {m: base_interval(q[m], LEVELS, "90") for m in models}
    res["raw_90_width_kw"] = {m: {g_: float((hi - lo)[masks[g_]].mean()) for g_ in ("ramp", "non-ramp", "sunny", "cloudy")} for m, (lo, hi) in w90.items()}

    # 5) calibration: re-create frozen calibrated intervals; WIS raw vs calibrated
    cal = np.load("experiments/final/dev_oof_calibration_v1.npz")
    meta = json.loads(Path("experiments/final/dev_oof_calibration_v1.json").read_text())
    org, tgt = c["org"], c["tgt"]
    cal_day = cal["origin_us"].astype("datetime64[us]").astype("datetime64[D]").astype(str)
    res["calibration"] = {}
    gt3, _ = terciles(g)
    for m in ("G3''-F", "G4", "E6-S"):
        raw, calib = {}, {}
        for nm, a in ALPHA.items():
            lo, hi = base_interval(q[m], LEVELS, nm)
            W = meta["W"][m]
            inits = {dd: nearest_init(cal["origin_us"], cal[f"{m}|{nm}"], org[day == dd].min(), W) for dd in np.unique(day)}
            raw[nm] = (lo, hi)
            calib[nm] = rolling_conformal_daily(org, tgt, day, lo, hi, y, a, W, inits)
        cov = lambda iv, msk: boot(((y >= iv[0]) & (y <= iv[1])).astype(float), day, sunny, msk)
        lo90 = calib["90"][0]
        res["calibration"][m] = {
            "coverage_ci": {nm: {g_: cov(calib[nm], masks[g_]) for g_ in ("overall", "ramp", "non-ramp")} for nm in ALPHA},
            "coverage_90_by_g_tercile": {k_: cov(calib["90"], v) for k_, v in gt3.items()},
            "lower_5pct_bound_coverage_falling_ramps": float(np.mean(y[masks["falling ramp"]] >= lo90[masks["falling ramp"]])),
            "wis_kw": {"raw": {g_: float(wis(q[m][:, 4], raw, y)[masks[g_]].mean()) for g_ in ("overall", "ramp", "non-ramp")},
                       "calibrated": {g_: float(wis(q[m][:, 4], calib, y)[masks[g_]].mean()) for g_ in ("overall", "ramp", "non-ramp")}},
        }
    res["check_H5_reproduced_90_coverage"] = res["calibration"]["G3''-F"]["coverage_ci"]["90"]["overall"][0]

    # 6) reliability of the nine quantile levels (raw ensemble)
    res["quantile_reliability"] = {m: {f"{lv:.2f}": float(np.mean(y <= q[m][:, i])) for i, lv in enumerate(LEVELS)} for m in ("G3''-F", "G4", "E6-S", "E4-B-fit")}

    # 7) forward period (category iv) where the saved ensembles allow
    if FWD.exists():
        f = np.load(FWD)
        fy, fday, fsun, fkn, fpc, ftau = f["y"], f["day"], f["sunny"].astype(bool), f["k_now"], f["pc_tgt"], float(f["tau"])
        fq = {m: f[f"q|{m}"] for m in ("G3''-F", "G4", "E6-S", "E4-B-fit")}
        fq["prob. persistence"] = prob_persistence(ref, fkn, fpc)
        fc = {m: crps_quantile_interp(v, fy, LEVELS) for m, v in fq.items()}
        ftw = {m: tw_crps(fq[m], fy, fpc, fkn, ftau) for m in ("G3''-F", "G4", "E6-S", "E4-B-fit")}
        fg_var = f["k_hist"].max(1) - f["k_hist"].min(1)
        ft3, fedges = terciles(fg_var)
        res["forward"] = {"n": int(len(fy)), "ramp_share": fwd_share,
                          "crps_kw": {m: float(v.mean()) for m, v in fc.items()},
                          "crps_skill_vs_prob_persistence": {m: 1 - float(fc[m].mean() / fc["prob. persistence"].mean()) for m in ("G3''-F", "G4", "E6-S", "E4-B-fit")},
                          "twcrps_kw": {m: float(v.mean()) for m, v in ftw.items()},
                          "twcrps_diff": {f"G3''-F - {comp}": boot(ftw["G3''-F"] - ftw[comp], fday, fsun) for comp in ("G4", "E6-S", "E4-B-fit")},
                          "past_15min_K_range_terciles": {"edges": fedges, **{f"G3''-F - {comp}": {k_: boot(fc["G3''-F"] - fc[comp], fday, fsun, v) for k_, v in ft3.items()}
                                                                              for comp in ("G4", "E6-S")}}}
    p = save("r16_panel_response.json", res)
    print("saved", p)
    print(json.dumps({k_: res[k_] for k_ in ("check_G4_rebuild_max_abs_kw", "check_twcrps_unweighted_vs_crps_kw", "check_H5_reproduced_90_coverage")}, default=float))


if __name__ == "__main__":
    main()
