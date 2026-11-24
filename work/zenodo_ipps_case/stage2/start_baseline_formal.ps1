$ErrorActionPreference='Stop'
$here=$PSScriptRoot
$root=Split-Path -Parent $here
python -u (Join-Path $here 'run_baseline_comparison.py') --algorithm cdr2 --output (Join-Path $root 'nine_cases/cdr2_runs.jsonl') *>> (Join-Path $root 'nine_cases/cdr2.log')
python -u (Join-Path $here 'run_baseline_comparison.py') --algorithm cdr3 --output (Join-Path $root 'nine_cases/cdr3_runs.jsonl') *>> (Join-Path $root 'nine_cases/cdr3.log')
python -u (Join-Path $here 'run_baseline_comparison.py') --algorithm cdr4 --output (Join-Path $root 'nine_cases/cdr4_runs.jsonl') *>> (Join-Path $root 'nine_cases/cdr4.log')
python -u (Join-Path $here 'run_baseline_comparison.py') --algorithm ga --output (Join-Path $root 'nine_cases/ga_runs.jsonl') *>> (Join-Path $root 'nine_cases/ga.log')
python -u (Join-Path $here 'run_baseline_comparison.py') --algorithm nojoint --output (Join-Path $root 'nine_cases/nojoint_runs.jsonl') *>> (Join-Path $root 'nine_cases/nojoint.log')
