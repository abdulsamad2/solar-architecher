"""R-R16: dump the forward-period ensembles (category iv) to disk, via the unchanged R-E3 code path.

Inference only with the existing R-E3 checkpoints and the R-E3 gates (refitted exactly as in revision_e3.main);
no training. Protocol: revision/protocols/R-R16_panel_response.md.
"""
from __future__ import annotations

import numpy as np
import torch

from src.clear_sky import ClearSkyPV  # noqa: F401  (anchor object type)
from src.revision_e3 import FOLDS, SEEDS, Split, ensemble_on, fit_anchor, fit_gates


def main():
    dev = Split("dev", torch.device("cuda"))
    anchor = fit_anchor(dev)
    day = dev.ds.day.astype(str)
    idx = np.flatnonzero(np.isin(day, FOLDS["eval_days"]))
    gates_by_seed = {s: fit_gates(s) for s in SEEDS}
    q, h60 = ensemble_on(dev, idx, anchor, gates_by_seed)
    tau = gates_by_seed[SEEDS[0]][1]
    pc = anchor(dev.rec_t)
    k = dev.pv / np.maximum(pc, 1.0)
    out = {f"q|{m}": v for m, v in q.items()}
    np.savez_compressed("experiments/R_E3/forward_ensembles_r16.npz", idx=idx, y=dev.pv[dev.ds.target_rows[idx]], day=day[idx],
                        sunny=np.array([FOLDS["day_labels"][x] for x in day[idx]]), h60=h60, tau=tau,
                        k_now=k[dev.ds.hist_rows[idx, -1]], k_tgt=k[dev.ds.target_rows[idx]],
                        k_hist=k[dev.ds.hist_rows[idx]], pc_tgt=np.maximum(pc[dev.ds.target_rows[idx]], 1.0),
                        origin_us=dev.ds.origin_time.astype("datetime64[us]").astype(np.int64)[idx], **out)
    print("saved forward ensembles", len(idx), sorted(out))


if __name__ == "__main__":
    main()
