# R-R17 GPU training queue (protocol: revision/protocols/R-R17_pv_only_calm.md).
# Usage: powershell -File scripts/r17_train_queue.ps1 -Stream D|F
# Stream D: development CV arms (PS15, PS15-L, P15-L, P60-L), seeds 42/123/456 x 5 blocked folds.
# Stream F: forward refits (1 chronological fold), seeds 42/123/456/789/1011.
param([Parameter(Mandatory = $true)][ValidateSet("D", "F")][string]$Stream)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force revision\logs | Out-Null
$status = "revision\logs\r17_queue_$Stream.status"
$common = @("--target", "csi", "--input", "csi", "--encoder", "pv_gru", "--patience", "5")
$short = @("--max-epochs", "15")
$long = @("--max-epochs", "60")

$jobs = @()
if ($Stream -eq "D") {
    $dv = @("--calib-holdout")
    $ev = @("--head", "event", "--frozen-thresholds", "reports/phase6_frozen_thresholds.json")
    foreach ($s in 42, 123, 456) {
        $jobs += , @("R-R17 PS15 s$s", ($dv + $ev + $short + @("--seed", "$s", "--label", "R-R17 PS15", "--out", "experiments/R_R17/PS15")))
        $jobs += , @("R-R17 PS15-L s$s", ($dv + $ev + $long + @("--seed", "$s", "--label", "R-R17 PS15-L", "--out", "experiments/R_R17/PS15_L")))
        $jobs += , @("R-R17 P15-L s$s", ($dv + $long + @("--head", "quantile", "--seed", "$s", "--label", "R-R17 P15-L", "--out", "experiments/R_R17/P15_L")))
        $jobs += , @("R-R17 P60-L s$s", ($dv + $long + @("--head", "quantile", "--e8-window", "H60", "--e8-features", "none", "--seed", "$s", "--label", "R-R17 P60-L", "--out", "experiments/R_R17/P60_L")))
    }
}
else {
    $fw = @("--folds", "revision/manifests/folds_forward_v1.json", "--fold-ids", "0")
    foreach ($s in 42, 123, 456, 789, 1011) {
        $jobs += , @("R-R17 fwd PS15 s$s", ($fw + $short + @("--head", "event", "--seed", "$s", "--label", "R-R17 fwd PS15", "--out", "experiments/R_E3/PS15")))
        $jobs += , @("R-R17 fwd PS15-L s$s", ($fw + $long + @("--head", "event", "--seed", "$s", "--label", "R-R17 fwd PS15-L", "--out", "experiments/R_E3/PS15_L")))
        $jobs += , @("R-R17 fwd P15-L s$s", ($fw + $long + @("--head", "quantile", "--seed", "$s", "--label", "R-R17 fwd P15-L", "--out", "experiments/R_E3/P15_L")))
    }
}

foreach ($j in $jobs) {
    $name, $args_ = $j
    $log = "revision\logs\" + ($name -replace '[^A-Za-z0-9_-]', '_') + ".log"
    $t0 = Get-Date
    "$(Get-Date -Format s) START $name" | Add-Content $status
    & $py -m src.train @common @args_ *> $log
    $rc = $LASTEXITCODE
    "$(Get-Date -Format s) END $name rc=$rc min=$([math]::Round(((Get-Date) - $t0).TotalMinutes, 1))" | Add-Content $status
}
"$(Get-Date -Format s) QUEUE $Stream DONE" | Add-Content $status
