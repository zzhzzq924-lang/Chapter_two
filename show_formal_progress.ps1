param(
    [string]$ProjectRoot = (Split-Path -Parent $MyInvocation.MyCommand.Path),
    [string]$Output = "work/job_nooverlap_v2_formal_7algorithms_v1"
)

Set-Location -LiteralPath $ProjectRoot
$runs = Join-Path $ProjectRoot (Join-Path $Output "runs.jsonl")
if (-not (Test-Path -LiteralPath $runs)) {
    Write-Output "completed=0 total=184"
    exit 0
}
$rows = @(Get-Content -LiteralPath $runs | Where-Object { $_.Trim() } | ForEach-Object { $_ | ConvertFrom-Json })
$valid = @($rows | Where-Object { $_.validation_ok -eq $true -and $_.budget_ok -eq $true }).Count
$unique = @($rows.run_id | Sort-Object -Unique).Count
$byAlgorithm = $rows | Group-Object algorithm | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Count)" }
Write-Output ("completed={0} unique={1} valid={2} remaining={3} total=184" -f $rows.Count, $unique, $valid, (184 - $unique))
Write-Output ($byAlgorithm -join " ")
$state = Join-Path $ProjectRoot (Join-Path $Output "runner_state.json")
if (Test-Path $state) { Get-Content $state }
