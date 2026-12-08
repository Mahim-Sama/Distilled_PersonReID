# Post-mid-term laptop queue. Resumable: a run whose metrics.json exists is skipped.
#   .\run_rest.ps1
# 1. Seeds 1 and 2 of baseline and jepa on the test set (is the +2.65 of jepa-canonical real?)
# 2. lambda_inv sweep on 100 held-out TRAIN identities (never the test set), with references
# 3. lambda_T sweep on the same held-out identities
$py = ".\.venv\Scripts\python.exe"
$jobs = @(
    @{ name = "baseline_s1"; args = "--method baseline --seed 1" },
    @{ name = "jepa_s1";     args = "--method jepa --seed 1" },
    @{ name = "baseline_s2"; args = "--method baseline --seed 2" },
    @{ name = "jepa_s2";     args = "--method jepa --seed 2" },
    @{ name = "val_baseline";     args = "--method baseline --val-ids 100" },
    @{ name = "val_jepa";         args = "--method jepa --val-ids 100" },
    @{ name = "val_inv_l1";       args = "--method invariant --val-ids 100 --lam-inv 1.0" },
    @{ name = "val_inv_l0.1";     args = "--method invariant --val-ids 100 --lam-inv 0.1" },
    @{ name = "val_inv_l0.01";    args = "--method invariant --val-ids 100 --lam-inv 0.01" },
    @{ name = "val_tangent_l1";    args = "--method tangent --val-ids 100 --lam-t 1.0" },
    @{ name = "val_tangent_l0.1";  args = "--method tangent --val-ids 100 --lam-t 0.1" },
    @{ name = "val_tangent_l0.01"; args = "--method tangent --val-ids 100 --lam-t 0.01" }
)
foreach ($j in $jobs) {
    if (Test-Path "results\$($j.name)\metrics.json") { "SKIP $($j.name) (already done)"; continue }
    "START $($j.name)  $(Get-Date -Format 'HH:mm:ss')"
    & $py train.py --name $j.name @($j.args -split ' ') 2>&1 | Tee-Object "results\console_$($j.name).txt"
    if ($LASTEXITCODE -ne 0) { "FAILED $($j.name) (exit $LASTEXITCODE); continuing" }
}
"QUEUE DONE  $(Get-Date -Format 'HH:mm:ss')"
