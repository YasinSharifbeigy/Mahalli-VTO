[CmdletBinding()]
param(
    [string]$MetricCache
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

if (-not $MetricCache) {
    $MetricCache = Join-Path $TryOnRoot 'models\.cache\metrics'
}

$output = Join-Path $TryOnRoot 'eval\tryon-r16-768x1024-female-face-l1\test-metrics'
New-Item -ItemType Directory -Force -Path $output | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $output "evaluation-$stamp.stdout.log"
$stderr = Join-Path $output "evaluation-$stamp.stderr.log"
$evaluator = Join-Path $PSScriptRoot 'evaluate_female_checkpoints.py'

try {
    Assert-TryOnFiles @($TryOnPython, $evaluator)
    if (-not (Test-Path -LiteralPath $MetricCache -PathType Container)) {
        throw "Metric package and weight cache not found: $MetricCache"
    }
    $running = Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq 'python.exe' -and $_.CommandLine -match 'evaluate_female_checkpoints\.py|flux_2_generate_image|train_face_l1\.py|train_with_previews\.py'
    }
    if ($running) {
        throw 'A FLUX2 training or evaluation process is already running.'
    }
    $arguments = @(
        '-u', ('"{0}"' -f $evaluator), '--experiment', 'face-l1',
        '--split', 'test', '--reuse-base', '--metric-cache', ('"{0}"' -f $MetricCache)
    )
    $process = Start-Process -FilePath $TryOnPython -ArgumentList $arguments -WorkingDirectory $TryOnRoot `
        -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -Wait -PassThru
    Add-Content -LiteralPath $stdout -Encoding UTF8 -Value "Evaluator exit code: $($process.ExitCode)"
    exit $process.ExitCode
}
catch {
    Add-Content -LiteralPath $stderr -Encoding UTF8 -Value $_.Exception.ToString()
    exit 1
}
