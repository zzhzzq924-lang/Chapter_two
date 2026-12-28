param([Parameter(Mandatory=$true)][string]$OutputDir,[switch]$Follow)
$ErrorActionPreference='Stop'
function Show-Progress {
    $statusPath=Join-Path $OutputDir 'status.json'
    if(Test-Path -LiteralPath $statusPath){
        $s=Get-Content -LiteralPath $statusPath -Raw -Encoding UTF8 | ConvertFrom-Json
        Write-Output "Phase=$($s.phase) Completed=$($s.completed)/$($s.planned) Remaining=$($s.remaining) Active=$($s.active_task)"
        if($s.blocker){Write-Output "BLOCKER: $($s.blocker)"}
    }
    $pidFile=Join-Path $OutputDir 'background_pid.json'
    if(Test-Path -LiteralPath $pidFile){
        $job=Get-Content -LiteralPath $pidFile -Raw -Encoding UTF8 | ConvertFrom-Json
        Write-Output "Worker PID=$($job.pid) Alive=$([bool](Get-Process -Id $job.pid -ErrorAction SilentlyContinue))"
    }
    $log=Join-Path $OutputDir 'main.log'
    if(Test-Path -LiteralPath $log){
        # The initial Windows PowerShell startup used its default UTF-16 append.
        # Normalize null padding for display; the original log stays untouched.
        $text=(Get-Content -LiteralPath $log -Raw -Encoding UTF8) -replace "`0",''
        ($text -split "`r?`n" | Where-Object {$_} | Select-Object -Last 8) | Write-Output
    }
}
do { Show-Progress; if($Follow){Start-Sleep -Seconds 5} } while($Follow)
