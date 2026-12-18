"""R-R19: G3 / G4 / SHADOW-MoE side by side (post hoc).

Re-scores saved predictions only; no model is trained or refitted. Official test = category (ii), forward = (iv).
Forward G3 is regenerated with the saved forward networks and selection-period gates (as src/revision_r17.forward);
the rebuilt G4 must reproduce the saved forward G4 ensemble and the rebuilt G3 the r17 value before anything is saved.

Variability terciles use the range of K over the preceding 15 min (issue-time information). Two boundary sets:
  eval  - empirical terciles of the evaluated forecasts themselves (as first reported; boundaries use the period)
  dev   - terciles fixed from earlier development forecasts only (test: all 497 development days;
          forward: development forecasts with origin before 2019-08-01, i.e. fit + selection period)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.clear_sky import ClearSkyPV
from src.metrics import crps_quantile_interp
from src.revision_common import H5, LEVELS, MAN, day_bootstrap, frozen_test_predictions, save, test_context
from src.revision_r16_panel import RD, gate_from_members, members
from src.skippd import SkippdForecastDataset

FWD = Path("experiments/R_E3/forward_ensembles_r16.npz")
MODELS = ("G3''-F", "G3", "G4")
PAIRS = (("G3''-F", "G3"), ("G3''-F", "G4"), ("G3", "G4"))


def dev_k_range(anchor, before=None):
    ds = SkippdForecastDataset(H5, MAN, "dev", preload=False)
    m = np.load(MAN)
    sel = m["hdf5_group"] == 0
    rec_t = m["times_us"][sel][np.argsort(m["hdf5_row"][sel])].astype("datetime64[us]")
    k = ds.pv.numpy().astype(float) / np.maximum(anchor(rec_t), 1.0)
    kh = k[ds.hist_rows]
    r = kh.max(1) - kh.min(1)
    if before is not None:
        r = r[ds.day.astype(str) < before]
    return r


def edges_from(x):
    return [float(v) for v in np.quantile(x, [1 / 3, 2 / 3])]


def split3(x, e):
    return {"least variable": x <= e[0], "middle": (x > e[0]) & (x <= e[1]), "most variable": x > e[1]}


def block(q, y, day, sunny, ramp, krange, edges):
    crps = {m: crps_quantile_interp(q[m], y, LEVELS) for m in MODELS}
    strata = {"overall": np.ones(len(y), bool), "sunny": sunny, "cloudy": ~sunny, "observed ramp": ramp}
    out = {"n": int(len(y)), "crps_kw": {}, "diff": {}, "terciles": {}}
    for g, msk in strata.items():
        out["crps_kw"][g] = {m: float(crps[m][msk].mean()) for m in MODELS}
        out["diff"][g] = {f"{a} - {b}": day_bootstrap((crps[a] - crps[b])[msk], day[msk], sunny[msk]) for a, b in PAIRS}
    for nm, e in edges.items():
        t3 = split3(krange, e)
        out["terciles"][nm] = {"edges": e, "n": {k: int(v.sum()) for k, v in t3.items()},
                               "ramp_share": {k: float(ramp[v].mean()) for k, v in t3.items()},
                               "crps_kw": {k: {m: float(crps[m][v].mean()) for m in MODELS} for k, v in t3.items()},
                               "diff": {k: {f"{a} - {b}": day_bootstrap((crps[a] - crps[b])[v], day[v], sunny[v]) for a, b in PAIRS}
                                        for k, v in t3.items()}}
    return out


def official_test():
    c = test_context()
    q = frozen_test_predictions(c["sample_ids"])
    e4, e6 = members("E4-B-fit"), members("E6-S")
    g4 = gate_from_members("G4", e4, e6)
    err = float(np.abs(g4 - q["G4"]).max())
    assert err < 1e-6, f"STOP: test G4 rebuild differs ({err})"
    q["G3"] = gate_from_members("G3", e4, e6)
    anchor = ClearSkyPV(RD["anchor_coef"])
    kh = c["pv"][c["ds"].hist_rows] / np.maximum(anchor(c["rec_t"])[c["ds"].hist_rows], 1.0)
    kr = kh.max(1) - kh.min(1)
    edges = {"eval": edges_from(kr), "dev": edges_from(dev_k_range(anchor))}
    out = block(q, c["y"], c["day"], c["sunny"], c["masks"]["ramp"], kr, edges)
    out["check_G4_rebuild_max_abs_kw"] = err
    return out


def forward():
    import torch
    from src import revision_e3 as e3
    from src.final_eval import Split
    f = np.load(FWD)
    dev = Split("dev", torch.device("cuda"))
    anchor = e3.fit_anchor(dev)
    idx = f["idx"]
    acc = {"G3": [], "G4": []}
    for s in e3.SEEDS:
        gates, tau = e3.fit_gates(s)
        e4, e6 = (e3.predict(dev, n, s, idx, anchor) for n in ("E4-B-fit", "E6-S"))
        acc["G3"].append(e3.blend(e4, e6, gates["G3"], tau))
        acc["G4"].append(e3.blend(e4, e6, gates["G4"], tau))
    g4 = np.mean(acc["G4"], 0)
    err = float(np.abs(g4 - f["q|G4"]).max())
    assert err < 1e-6, f"STOP: forward G4 rebuild differs ({err})"
    q = {"G3''-F": f["q|G3''-F"], "G4": f["q|G4"], "G3": np.mean(acc["G3"], 0)}
    y, day, sunny = f["y"], f["day"], f["sunny"].astype(bool)
    ramp = np.abs(f["k_tgt"] - f["k_now"]) >= float(f["tau"])
    kr = f["k_hist"].max(1) - f["k_hist"].min(1)
    edges = {"eval": edges_from(kr), "dev": edges_from(dev_k_range(anchor, before="2019-08-01"))}
    out = block(q, y, day, sunny, ramp, kr, edges)
    g3 = out["crps_kw"]["overall"]["G3"]
    r17 = json.loads(Path("revision/results/r17_pv_only_calm.json").read_text())["forward"]["crps_kw"]["G3"]["overall"]
    assert abs(g3 - r17) < 1e-6, f"STOP: forward G3 differs from r17 ({g3} vs {r17})"
    out["check_G4_rebuild_max_abs_kw"] = err
    out["check_G3_vs_r17_abs_kw"] = abs(g3 - r17)
    return out


def main():
    res = {"label": "POST HOC (ii official test, iv forward); re-scoring of saved models, nothing refitted",
           "test": official_test(), "forward": forward()}
    p = save("r19_g3g4.json", res)
    print("saved", p)
    for ev in ("test", "forward"):
        r = res[ev]
        print(ev, {g: {m: round(v, 3) for m, v in d.items()} for g, d in r["crps_kw"].items()})
        for nm, t in r["terciles"].items():
            print(" ", nm, "edges", [round(v, 4) for v in t["edges"]])
            for k, d in t["crps_kw"].items():
                print("   ", k, {m: round(v, 3) for m, v in d.items()},
                      {pp: [round(x, 3) for x in t["diff"][k][pp]] for pp in t["diff"][k]})


if __name__ == "__main__":
    main()
