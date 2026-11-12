param(
    [string]$ProjectRoot = (Split-Path -Parent $MyInvocation.MyCommand.Path),
    [string]$Output = "work/job_nooverlap_v2_formal_7algorithms_v1"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $ProjectRoot
$outPath = Join-Path $ProjectRoot $Output
New-Item -ItemType Directory -Force -Path $outPath | Out-Null
$logPath = Join-Path $outPath "formal_run.log"
$statePath = Join-Path $outPath "runner_state.json"

$state = [ordered]@{
    started_at = (Get-Date).ToString("o")
    project_root = $ProjectRoot
    output = $Output
    git_head = (git rev-parse HEAD).Trim()
    command = "python -B -m j_rqs.job_nooverlap_formal_7algorithms --output $Output"
}
$state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

try {
    & python -B -m j_rqs.job_nooverlap_formal_7algorithms --output $Output 2>&1 | Tee-Object -FilePath $logPath -Append
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0) {
        & python -B -m j_rqs.job_nooverlap_formal_acceptance --project-root $ProjectRoot --output $Output 2>&1 | Tee-Object -FilePath (Join-Path $outPath "acceptance.log") -Append
        $acceptanceCode = $LASTEXITCODE
        if ($acceptanceCode -ne 0) { $exitCode = $acceptanceCode }
    }
    $state.finished_at = (Get-Date).ToString("o")
    $state.exit_code = $exitCode
    $state.status = if ($exitCode -eq 0) { "COMPLETED" } else { "FAILED_OR_ACCEPTANCE_INCOMPLETE" }
    $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    exit $exitCode
}
catch {
    $_ | Out-String | Add-Content -LiteralPath $logPath -Encoding UTF8
    $state.finished_at = (Get-Date).ToString("o")
    $state.status = "EXCEPTION"
    $state.error = $_.Exception.ToString()
    $state | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
    throw
}
