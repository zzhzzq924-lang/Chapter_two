param(
    [int]$WatchedPid,
    [string]$ProjectRoot = (Split-Path -Parent $MyInvocation.MyCommand.Path),
    [string]$Output = "work/job_nooverlap_v2_formal_7algorithms_v1"
)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot
while (Get-Process -Id $WatchedPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
& python -B -m j_rqs.job_nooverlap_formal_acceptance --project-root $ProjectRoot --output $Output 2>&1 | Tee-Object -FilePath (Join-Path $ProjectRoot (Join-Path $Output "acceptance.log")) -Append
exit $LASTEXITCODE
