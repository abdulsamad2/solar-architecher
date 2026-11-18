"""R-R17: does the calm-condition expert need sky images? PV-only arms trained to early stopping (post hoc).

Protocol: revision/protocols/R-R17_pv_only_calm.md. Development out-of-fold = category (iii), official test = (ii),
forward period = (iv). Every gate is refitted with the frozen procedure (src.gate7b.select_and_fit, features g and d)
on calibration samples only: each member's calibration days (development/test) or the selection period (forward).

--selfcheck: E6-S stands in for the PV-only calm expert; the refitted blends must reproduce the frozen test G3''-F and
the R-E3 forward G3''-F ensembles. Run it before the real analysis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.final_eval import blend
from src.gate7b import raw_features, select_and_fit
from src.metrics import crps_quantile_interp
from src.revision_common import LEVELS, frozen_test_predictions, save, test_context

TAU_FOLD = json.loads(Path("reports/phase6_frozen_thresholds.json").read_text())
DEV_ROOT = {"E4-B-fit": "experiments/E4_calib/v1/csi", "E6-S": "experiments/E6/v1/E6-S/csi", "A2": "experiments/E9/v1/A2/csi",
            "P15": "experiments/R_E1/P15/csi", "P60": "experiments/R_E1/P60/csi",
            "PS15": "experiments/R_R17/PS15/csi", "PS15-L": "experiments/R_R17/PS15_L/csi",
            "P15-L": "experiments/R_R17/P15_L/csi", "P60-L": "experiments/R_R17/P60_L/csi"}
FWD_DIR = {"E4-B-fit": "E4-B-fit", "E6-S": "E6-S", "A2": "A2", "P15": "P15", "PS15": "PS15", "PS15-L": "PS15_L", "P15-L": "P15_L"}
STRATA = ("overall", "sunny", "cloudy", "ramp", "non-ramp")


def sub(d, m):
    return {k: (v[m] if np.ndim(v) and len(v) == len(m) else v) for k, v in d.items()}


def fit_g(dc, rc, tau):
    assert np.array_equal(dc["sample_ids"], rc["sample_ids"]), "STOP: calibration samples differ"
    order = np.argsort(rc["origin_time_us"], kind="stable")
    return select_and_fit(raw_features(dc, rc, tau), ("g", "d"), dc["pred_q"], rc["pred_q"], rc["target"], LEVELS, order)


def common_ids():
    from src.e8_features import FEAT
    win = np.load(FEAT / "e8_windows_v1.npz")
    return win["sample_ids"][win["eligible_common"]]


# ---------------------------------------------------------------- convergence
def convergence():
    out = {}
    for name in ("PS15", "PS15-L", "P15-L", "P60-L"):
        for s in (42, 123, 456):
            f = Path(DEV_ROOT[name]) / f"seed{s}" / "summary.json"
            if f.exists():
                out.setdefault(f"dev {name}", {})[str(s)] = [(v["best_epoch"], v["epochs_run"]) for v in json.loads(f.read_text()).values()]
    for name in ("PS15", "PS15-L", "P15-L"):
        for s in (42, 123, 456, 789, 1011):
            f = Path("experiments/R_E3") / FWD_DIR[name] / "csi" / f"seed{s}" / "summary.json"
            if f.exists():
                out.setdefault(f"forward {name}", {})[str(s)] = [(v["best_epoch"], v["epochs_run"]) for v in json.loads(f.read_text()).values()]
    cap = {"PS15": 15}
    runs = {k: [(b, r) for v in d.values() for b, r in v] for k, d in out.items()}
    # protocol: "any run that still reaches 60 is reported" -> training ended by the cap, not by early stopping
    out["n_runs"] = {k: len(v) for k, v in runs.items()}
    out["n_runs_reaching_cap"] = {k: sum(r == cap.get(k.split()[-1], 60) for b, r in v) for k, v in runs.items()}
    out["n_runs_best_epoch_at_cap"] = {k: sum(b == r == cap.get(k.split()[-1], 60) for b, r in v) for k, v in runs.items()}
    return out


# ---------------------------------------------------------------- development (iii)
def development():
    from src import revision_e1_e4 as e1
    e1.ROOT.update({k: v for k, v in DEV_ROOT.items() if k not in e1.ROOT})
    folds_doc = json.loads(Path("data/manifests/folds_blocked5_v1.json").read_text())
    from src.gate2_report import ramp_labels
    rl = ramp_labels("data/raw/2017_2019_images_pv_processed.hdf5", "data/manifests/forecast_tol30_v2.npz", folds_doc)
    full = e1.compare(("PS15", "PS15-L", "E6-S", "P15-L", "P15", "E4-B-fit"),
                      [("PS15", "E6-S"), ("PS15-L", "E6-S"), ("PS15-L", "PS15"), ("P15-L", "E4-B-fit"), ("P15-L", "P15")],
                      None, rl, folds_doc, "R17 dev full")
    common = e1.compare(("P60-L", "P60", "A2"), [("P60-L", "A2"), ("P60-L", "P60")], common_ids(), rl, folds_doc, "R17 dev common")
    return {"full": full, "common": common}


# ---------------------------------------------------------------- official test (ii)
def dump_test(models):
    from src import revision_posthoc_dump as pd
    for n in models:
        pd.EXPERTS[n] = (Path(DEV_ROOT[n]), "H60" if n == "P60-L" else "H15")
    pd.main(list(models))


def tmem(name):
    return dict(np.load(f"experiments/R_posthoc/test_members_{name}.npz"))


def mdict(d, j):
    return {"pred_q": d["pred_q"][j], "pclear_target_kw": d["pclear_target_kw"][j], "pclear_now_kw": d["pclear_now_kw"][j],
            "pv_now_kw": d["pv_now_kw"], "quantile_levels": LEVELS}


def cal(name, s, k):
    return dict(np.load(Path(DEV_ROOT[name]) / f"seed{s}" / f"fold_{k}" / "preds_cal.npz"))


def test_blends(calm, direct15="E4-B-fit"):
    """Per member: G3 on (direct15, calm) everywhere, G3'' on (A2, calm) where the 60-min history exists."""
    c = test_context()
    h60 = c["h60"]
    cm, dm, am = tmem(calm), tmem(direct15), tmem("A2")
    common = common_ids()
    g3, g3ppf = [], []
    for j, (s, k) in enumerate(dm["members"]):
        s, k = int(s), int(k)
        assert tuple(cm["members"][j]) == (s, k) == tuple(am["members"][j])
        tau = TAU_FOLD[str(k)]["training_labels_fit_days"]
        rc, dc = cal(calm, s, k), cal(direct15, s, k)
        q = blend(mdict(dm, j), mdict(cm, j), fit_g(dc, rc, tau), tau)
        g3.append(q.copy())
        rcc = sub(rc, np.isin(rc["sample_ids"], common))
        ac = cal("A2", s, k)
        ac = sub(ac, np.isin(ac["sample_ids"], common))
        q[h60] = blend(sub(mdict(am, j), h60), sub(mdict(cm, j), h60), fit_g(ac, rcc, tau), tau)
        g3ppf.append(q)
    return np.mean(g3, 0), np.mean(g3ppf, 0)


def score_block(q, y, day, sunny, masks, tw_args, pairs):
    from src.revision_r16_panel import boot, tw_crps
    crps = {m: crps_quantile_interp(v, y, LEVELS) for m, v in q.items()}
    tw = {m: tw_crps(v, y, *tw_args) for m, v in q.items()}
    return {"crps_kw": {m: {g: float(v[masks[g]].mean()) for g in STRATA} for m, v in crps.items()},
            "twcrps_kw": {m: float(v.mean()) for m, v in tw.items()},
            "diff": {f"{a} - {b}": {**{g: boot(crps[a] - crps[b], day, sunny, masks[g]) for g in STRATA},
                                    "twcrps": boot(tw[a] - tw[b], day, sunny)} for a, b in pairs}}


def official_test(selfcheck=False):
    c = test_context()
    q = frozen_test_predictions(c["sample_ids"])
    from src.clear_sky import ClearSkyPV
    from src.revision_r16_panel import RD
    pc_t = np.maximum(ClearSkyPV(RD["anchor_coef"])(c["rec_t"])[c["ds"].target_rows], 1.0)
    if selfcheck:
        g3, g3ppf = test_blends("E6-S")
        return {"selfcheck_G3''-F_max_abs_kw": float(np.abs(g3ppf - q["G3''-F"]).max())}
    out = {}
    g3_e6, chk = test_blends("E6-S")
    out["check_G3''-F_rebuild_max_abs_kw"] = float(np.abs(chk - q["G3''-F"]).max())
    assert out["check_G3''-F_rebuild_max_abs_kw"] < 1e-6, "STOP: G3''-F rebuild differs"
    qq = {m: q[m] for m in ("G3''-F", "G4", "E6-S", "E4-B-fit")}
    qq["G3"] = g3_e6
    qq["G3/pvcalm"], qq["G3''-F/pvcalm"] = test_blends("PS15-L")
    qq["G3-PV"] = test_blends("PS15-L", direct15="P15-L")[0]
    for n in ("PS15", "PS15-L", "P15-L", "P15"):
        qq[n] = np.mean(tmem(n)["pred_q"], 0)
    h60 = c["h60"]
    pairs = [("PS15-L", "E6-S"), ("PS15", "E6-S"), ("G3''-F/pvcalm", "G3''-F"), ("G3/pvcalm", "G3"),
             ("G3-PV", "G3''-F"), ("G3-PV", "G4"), ("G3-PV", "E4-B-fit"), ("G3''-F/pvcalm", "E4-B-fit"), ("G3''-F", "E4-B-fit"),
             ("P15-L", "E4-B-fit"), ("P15-L", "P15")]
    out |= score_block(qq, c["y"], c["day"], c["sunny"], c["masks"], (pc_t, c["k_now"], c["tau"]), pairs)
    # 60-min population: P60-L vs A2 and P60
    a2, p60l = np.nanmean(tmem("A2")["pred_q"], 0)[h60], np.nanmean(tmem("P60-L")["pred_q"], 0)[h60]
    p60 = np.nanmean(tmem("P60")["pred_q"], 0)[h60]
    yy, dd, ss = c["y"][h60], c["day"][h60], c["sunny"][h60]
    mm = {g: v[h60] for g, v in c["masks"].items()}
    from src.revision_r16_panel import boot
    cc = {n: crps_quantile_interp(v, yy, LEVELS) for n, v in (("A2", a2), ("P60-L", p60l), ("P60", p60))}
    out["h60_population"] = {"n": int(h60.sum()), "crps_kw": {n: {g: float(v[mm[g]].mean()) for g in STRATA} for n, v in cc.items()},
                             "diff": {f"P60-L - {b}": {g: boot(cc["P60-L"] - cc[b], dd, ss, mm[g]) for g in STRATA} for b in ("A2", "P60")}}
    # share of the H1 gain kept without images in the calm expert
    h1 = out["diff"]["G3''-F - E4-B-fit"]["overall"][0]
    out["H1_share_kept_with_pv_calm"] = out["diff"]["G3''-F/pvcalm - E4-B-fit"]["overall"][0] / h1
    return out


# ---------------------------------------------------------------- forward period (iv)
def forward(selfcheck=False):
    import torch

    from src import revision_e3 as e3
    from src.final_eval import Split
    f = np.load("experiments/R_E3/forward_ensembles_r16.npz")
    dev = Split("dev", torch.device("cuda"))
    anchor = e3.fit_anchor(dev)
    idx, h60 = f["idx"], f["h60"].astype(bool)
    calm_name = "E6-S" if selfcheck else "PS15-L"
    acc = {m: [] for m in ("G3''-F", "G3", "G3/pvcalm", "G3''-F/pvcalm", "G3-PV", "PS15", "PS15-L", "P15-L")}
    for s in e3.SEEDS:
        sp = {n: e3.sel_preds(FWD_DIR[n], s) for n in ("E4-B-fit", "E6-S", "A2", calm_name, "P15-L") if (n != "P15-L" or not selfcheck)}
        tau = float(sp["E6-S"]["tau"])
        pr = {n: e3.predict(dev, FWD_DIR[n], s, idx, anchor) for n in sp if n != "A2"}
        pr["A2"] = e3.predict(dev, "A2", s, idx[h60], anchor)
        a = sp["A2"]

        def g3pp(calm):
            rc = e3.sub(sp[calm], np.isin(sp[calm]["sample_ids"], a["sample_ids"]))
            q = blend(pr["E4-B-fit"], pr[calm], fit_g(sp["E4-B-fit"], sp[calm], tau), tau)
            q2 = q.copy()
            q2[h60] = blend(pr["A2"], e3.sub(pr[calm], h60), fit_g(a, rc, tau), tau)
            return q, q2

        acc["G3"].append(g3pp("E6-S")[0]); acc["G3''-F"].append(g3pp("E6-S")[1])
        if selfcheck:
            continue
        q, q2 = g3pp("PS15-L")
        acc["G3/pvcalm"].append(q); acc["G3''-F/pvcalm"].append(q2)
        acc["G3-PV"].append(blend(pr["P15-L"], pr["PS15-L"], fit_g(sp["P15-L"], sp["PS15-L"], tau), tau))
        acc["PS15-L"].append(pr["PS15-L"]["pred_q"]); acc["P15-L"].append(pr["P15-L"]["pred_q"])
        acc["PS15"].append(e3.predict(dev, "PS15", s, idx, anchor)["pred_q"])
    rebuilt = np.mean(acc["G3''-F"], 0)
    err = float(np.abs(rebuilt - f["q|G3''-F"]).max())
    if selfcheck:
        return {"selfcheck_forward_G3''-F_max_abs_kw": err}
    assert err < 1e-6, f"STOP: forward G3''-F rebuild differs ({err})"
    qq = {m: np.mean(v, 0) for m, v in acc.items()}
    qq |= {m: f[f"q|{m}"] for m in ("G4", "E6-S", "E4-B-fit", "P15")}
    y, day, sunny, kn, pc, tau = f["y"], f["day"], f["sunny"].astype(bool), f["k_now"], f["pc_tgt"], float(f["tau"])
    dk = f["k_tgt"] - kn
    ramp = np.abs(dk) >= tau
    masks = {"overall": np.ones(len(y), bool), "sunny": sunny, "cloudy": ~sunny, "ramp": ramp, "non-ramp": ~ramp}
    pairs = [("PS15-L", "E6-S"), ("PS15", "E6-S"), ("G3''-F/pvcalm", "G3''-F"), ("G3/pvcalm", "G3"),
             ("G3-PV", "G3''-F"), ("G3-PV", "G4"), ("G3-PV", "E4-B-fit"), ("G3''-F/pvcalm", "E4-B-fit"), ("G3''-F", "E4-B-fit"),
             ("P15-L", "E4-B-fit"), ("P15-L", "P15")]
    out = {"check_forward_G3''-F_rebuild_max_abs_kw": err, "n": int(len(y))}
    out |= score_block(qq, y, day, sunny, masks, (pc, kn, tau), pairs)
    h1 = out["diff"]["G3''-F - E4-B-fit"]["overall"][0]
    out["H1_share_kept_with_pv_calm"] = out["diff"]["G3''-F/pvcalm - E4-B-fit"]["overall"][0] / h1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--skip-dump", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        print(official_test(True))
        print(forward(True))
        return
    if not a.skip_dump:
        dump_test(("PS15", "PS15-L", "P15-L", "P60-L"))
    res = {"protocol": "revision/protocols/R-R17_pv_only_calm.md", "label": "POST HOC (iii development, ii test, iv forward)",
           "convergence": convergence(), "development": development(), "test": official_test(), "forward": forward()}
    t = res["test"]
    est, lo, hi = t["diff"]["G3''-F/pvcalm - G3''-F"]["overall"]
    res["verdict_Q1"] = ("no image contribution to the calm expert detected (|est| < 0.02 kW, CI covers 0)" if lo <= 0 <= hi and abs(est) < 0.02
                         else "images add to the calm expert (CI above 0)" if lo > 0
                         else "PV-only calm expert better (CI below 0)" if hi < 0 else "CI covers 0 but |est| >= 0.02 kW (inconclusive)")
    p = save("r17_pv_only_calm.json", res)
    print("saved", p)
    print(res["verdict_Q1"])
    print(json.dumps({k: res["test"]["diff"][k]["overall"] for k in res["test"]["diff"]}, default=float))
    print(json.dumps({k: res["forward"]["diff"][k]["overall"] for k in res["forward"]["diff"]}, default=float))
    print(res["convergence"]["n_runs_reaching_cap"], res["convergence"]["n_runs_best_epoch_at_cap"])


if __name__ == "__main__":
    main()
