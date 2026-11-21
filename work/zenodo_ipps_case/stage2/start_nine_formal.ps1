param([ValidateSet('b2','no_kg_joint')][string]$Mode='b2',[int]$Budget=1,[double]$Seconds=180)
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root ("nine_cases\formal_{0}_B{1}.jsonl" -f $Mode,$Budget)
$log = Join-Path $root ("nine_cases\formal_{0}_B{1}.log" -f $Mode,$Budget)
python -u (Join-Path $PSScriptRoot 'run_nine_formal.py') --mode $Mode --budget $Budget --seconds $Seconds --output $out *>> $log
