foreach ($m in "baseline","jepa","tangent","random","invariant") { python train.py --method $m 2>&1 | Tee-Object "results\console_$m.txt"; if ($LASTEXITCODE -ne 0) { "STOPPED at $m"; break } }
