param(
    [Parameter(Mandatory=$true)][string]$OutputDir,
    [string]$PythonExe = 'python',
    [switch]$Worker
)
$ErrorActionPreference = 'Stop'
$PythonExe = (Get-Command $PythonExe -ErrorAction Stop).Source
$root = Split-Path $PSScriptRoot -Parent
$entry = Join-Path $PSScriptRoot 'ch2_audit_ablation.py'
$out = [IO.Path]::GetFullPath($OutputDir)
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log = Join-Path $out 'main.log'
$pidPath = Join-Path $out 'background_pid.json'
if (-not $Worker) {
    if (Test-Path -LiteralPath $pidPath) {
        $old = Get-Content -LiteralPath $pidPath -Raw | ConvertFrom-Json
        if (Get-Process -Id $old.pid -ErrorAction SilentlyContinue) { throw "Existing worker is alive: $($old.pid)" }
    }
    $arguments = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -Worker -OutputDir "{1}" -PythonExe "{2}"' -f $PSCommandPath,$out,$PythonExe
    $process = Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru
    @{pid=$process.Id;started_at=(Get-Date).ToString('o');output=$out;log=$log;launcher=$PSCommandPath} | ConvertTo-Json | Set-Content -LiteralPath $pidPath -Encoding UTF8
    Write-Output "STARTED worker PID=$($process.Id) log=$log"
    exit 0
}
Set-Location -LiteralPath $root
$env:PYTHONUTF8='1'
$env:PYTHONUNBUFFERED='1'
$guard = $null
try {
    $guard = [IO.File]::Open((Join-Path $out 'pipeline.lock'),[IO.FileMode]::OpenOrCreate,[IO.FileAccess]::ReadWrite,[IO.FileShare]::None)
    "$(Get-Date -Format o) WORKER START PID=$PID" | Out-File -LiteralPath $log -Append -Encoding UTF8
    foreach ($command in @('audit','run-no-joint','summarize')) {
        "$(Get-Date -Format o) COMMAND $command" | Out-File -LiteralPath $log -Append -Encoding UTF8
        & $PythonExe -B -u $entry $command --output-dir $out 2>&1 | Out-File -LiteralPath $log -Append -Encoding UTF8
        if ($LASTEXITCODE -ne 0) { throw "Command $command exited $LASTEXITCODE; see status.json and main.log" }
    }
    "$(Get-Date -Format o) PIPELINE FINISHED; inspect status.json for valid completion count" | Out-File -LiteralPath $log -Append -Encoding UTF8
} catch {
    "$(Get-Date -Format o) PIPELINE STOPPED: $_" | Out-File -LiteralPath $log -Append -Encoding UTF8
    @{at=(Get-Date).ToString('o');error=$_.ToString();pid=$PID} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $out 'pipeline_error.json') -Encoding UTF8
    exit 1
} finally {
    if ($guard) { $guard.Dispose() }
}
