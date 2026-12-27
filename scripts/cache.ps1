[CmdletBinding()]
param(
    [string]$PreparedDirectory = 'data\prepared-768x1024-prompts3',
    [ValidateSet('All', 'Latents', 'Text')][string]$Stage = 'All',
    [switch]$SkipExisting
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$prepared = Get-TryOnPath $PreparedDirectory
$datasetConfig = Join-Path $prepared 'train.toml'
Assert-TryOnFiles @($datasetConfig, (Join-Path $prepared 'train.jsonl'))

$shared = @('--model_version', 'klein-base-4b', '--dataset_config', $datasetConfig, '--device', 'cuda', '--num_workers', '2')
if ($SkipExisting) {
    $shared += '--skip_existing'
}

$lock = Open-TryOnCacheLock $prepared
try {
    if ($Stage -in @('All', 'Latents')) {
        Assert-TryOnFiles @($TryOnVae)
        Invoke-TryOnPython (@('-m', 'musubi_tuner.flux_2_cache_latents', '--vae', $TryOnVae, '--vae_dtype', 'float32') + $shared)
        Assert-TryOnCache -PreparedDirectory $prepared -Kinds Latents
    }
    if ($Stage -in @('All', 'Text')) {
        Assert-TryOnFiles @($TryOnTextEncoder, $TryOnTextShardTwo)
        Invoke-TryOnPython (@('-m', 'musubi_tuner.flux_2_cache_text_encoder_outputs', '--text_encoder', $TryOnTextEncoder, '--batch_size', '1') + $shared)
        Assert-TryOnCache -PreparedDirectory $prepared -Kinds Text
    }
}
finally {
    $lock.Dispose()
}
