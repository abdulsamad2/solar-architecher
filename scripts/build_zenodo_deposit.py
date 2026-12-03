"""Build the Zenodo deposit of the files that are not in git: model checkpoints, the development calibration scores
and the post hoc per-member test predictions used in the article. Paths inside the zip are repository-relative, so
unzipping it at the repository root puts every file where the code expects it.

Usage (repository root): python scripts/build_zenodo_deposit.py OUT_DIR
Writes OUT_DIR/shadow-moe_models_and_predictions.zip and OUT_DIR/SHA256SUMS.txt.
"""
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

# runs reported in the article; analyses not reported (R_X*, R_R8, R_M*, H0, diagnostics) are left out
INCLUDE = ["E2E3_cnn_gru", "E3b_csi_inputs", "E4_quantile", "E4_calib", "E6", "E7b_gate", "E8", "E9", "F_physics",
           "R_E1", "R_E3", "R_E4", "R_R17"]
EXTRA = ["experiments/final/dev_oof_calibration_v1.npz", "experiments/E1_sunset_port/tol30_v2/preds_test.npz"]
SUFFIX = {".pt", ".pth", ".npz", ".npy"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main(out: Path):
    tracked = set(subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n"))
    files = set()
    for d in INCLUDE:
        files |= {p for p in Path("experiments", d).rglob("*") if p.suffix in SUFFIX}
    files |= {p for p in Path("experiments/R_posthoc").glob("test_members_*.npz")}
    files |= {Path(p) for p in EXTRA}
    inv = json.loads(Path("reports/checkpoint_inventory.json").read_text())["files"]
    files |= {Path(p) for p in inv if not p.startswith("data/")}  # the frozen inventory except the rebuildable manifests
    files = sorted(p for p in files if p.exists() and p.as_posix() not in tracked)
    missing = [p for p in inv if not p.startswith("data/") and not Path(p).exists()]
    assert not missing, f"frozen inventory files missing: {missing[:5]}"
    out.mkdir(parents=True, exist_ok=True)
    sums = [f"{sha(p)}  {p.as_posix()}" for p in files]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    with zipfile.ZipFile(out / "shadow-moe_models_and_predictions.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.as_posix())
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    size = sum(p.stat().st_size for p in files) / 2**20
    print(f"{len(files)} files, {size:.0f} MB uncompressed -> {out / 'shadow-moe_models_and_predictions.zip'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
