$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$metrics = Join-Path $PSScriptRoot 'evaluate_female_checkpoints.py'
$identity = Join-Path $PSScriptRoot 'evaluate_face_identity.py'
$cache = Join-Path $TryOnRoot 'models\.cache\metrics'
Assert-TryOnFiles @($TryOnPython, $metrics, $identity)
Invoke-TryOnPython @('-u', $metrics, '--experiment', 'arcface', '--split', 'test', '--reuse-base', '--metric-cache', $cache)
Invoke-TryOnPython @('-u', $identity, '--split', 'test')
