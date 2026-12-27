[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')][string]$RunName,
    [string]$PreparedDirectory = 'data\prepared-768x1024-prompts3',
    [string]$Config = 'configs\klein-4b-r16.toml',
    [switch]$Smoke,
    [ValidateRange(0, 13)][int]$BlocksToSwap,
    [ValidateRange(1, 1000000)][int]$MaxSteps,
    [ValidateRange(1, 1000)][int]$PreviewDenoiseSteps = 50,
    [string]$ResumeState,
    [string]$FaceCrops,
    [ValidateRange(0.0, [double]::MaxValue)][double]$FaceLossWeight = 0.05,
    [ValidateRange(0.0, 1.0)][double]$FaceMaxNoise = 0.5,
    [string]$ArcFaceWeights,
    [string]$ArcFaceTargets,
    [ValidateRange(0.0, [double]::MaxValue)][double]$ArcFaceWeight = 0.01
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

$useArcFace = $ArcFaceWeights -or $ArcFaceTargets
if ($useArcFace -and (-not $ArcFaceWeights -or -not $ArcFaceTargets -or $ArcFaceWeight -le 0)) {
    throw 'ArcFace requires -ArcFaceWeights, -ArcFaceTargets, and a positive -ArcFaceWeight.'
}
if (($FaceCrops -or $useArcFace) -and -not $PSBoundParameters.ContainsKey('PreparedDirectory')) {
    $PreparedDirectory = 'data\prepared-768x1024-female'
}
if ($useArcFace -and -not $FaceCrops) {
    $FaceCrops = Join-Path $PreparedDirectory 'face-crops.json'
}
if (-not $RunName -and $FaceCrops) {
    $RunName = if ($Smoke) { 'smoke-female-face-l1' } else { 'tryon-r16-768x1024-female-face-l1' }
    if ($useArcFace) { $RunName += '-arcface' }
}
elseif (-not $RunName) {
    $RunName = if ($Smoke) { 'smoke-prompts3' } else { 'tryon-r16-768x1024-prompts3' }
}
if ($ResumeState -and ($Smoke -or -not $PSBoundParameters.ContainsKey('MaxSteps'))) {
    throw 'Resume with a fresh run name and -MaxSteps set to the additional number of updates.'
}

$prepared = Get-TryOnPath $PreparedDirectory
$datasetConfig = Join-Path $prepared 'train.toml'
$trainingConfig = Get-TryOnPath $Config
$runDirectory = Join-Path (Join-Path $TryOnRoot 'runs') $RunName
Assert-TryOnFiles @($TryOnPython, $datasetConfig, $trainingConfig, $TryOnDiT, $TryOnVae, $TryOnTextEncoder, $TryOnTextShardTwo)
if ($FaceCrops) {
    $faceTrainer = Join-Path $PSScriptRoot 'train_face_l1.py'
    $faceManifest = Get-TryOnPath $FaceCrops
    Assert-TryOnFiles @($faceTrainer, $faceManifest)
    $trainerArguments = @($faceTrainer)
    if ($useArcFace) {
        $identityWeights = Get-TryOnPath $ArcFaceWeights
        $identityTargets = Get-TryOnPath $ArcFaceTargets
        Assert-TryOnFiles @($identityWeights, $identityTargets)
    }
}
elseif ($Smoke) {
    $trainerArguments = @('-m', 'musubi_tuner.flux_2_train_network')
}
else {
    $previewTrainer = Join-Path $PSScriptRoot 'train_with_previews.py'
    Assert-TryOnFiles @($previewTrainer)
    $trainerArguments = @($previewTrainer)
}
if (-not $Smoke) {
    $previewIndex = Join-Path $prepared 'test-index.csv'
    Assert-TryOnFiles @($previewIndex)
    $trainerArguments += @('--preview_index', $previewIndex, '--preview_denoise_steps', "$PreviewDenoiseSteps")
}
if (Test-Path -LiteralPath $runDirectory) {
    throw "Choose a fresh run name. This output folder already exists: $runDirectory"
}

$overrides = @()
if ($Smoke) {
    $smokeSteps = if ($PSBoundParameters.ContainsKey('MaxSteps')) { $MaxSteps } else { 10 }
    $smokeWarmup = [Math]::Min(5, $smokeSteps - 1)
    $overrides += @('--max_train_steps', "$smokeSteps", '--lr_warmup_steps', "$smokeWarmup", '--save_every_n_steps', "$smokeSteps")
}
elseif ($PSBoundParameters.ContainsKey('MaxSteps')) {
    $overrides += @('--max_train_steps', "$MaxSteps")
}
if ($PSBoundParameters.ContainsKey('BlocksToSwap')) {
    $overrides += @('--blocks_to_swap', "$BlocksToSwap")
}
if ($ResumeState) {
    $resume = Get-TryOnPath $ResumeState
    if (-not (Test-Path -LiteralPath $resume -PathType Container)) {
        throw "Training state directory not found: $resume"
    }
    $overrides += @('--resume', $resume)
}

$lock = Open-TryOnCacheLock $prepared
try {
    Assert-TryOnCache -PreparedDirectory $prepared -Kinds Latents, Text
    New-Item -ItemType Directory -Path $runDirectory | Out-Null
    $configSnapshot = Join-Path $runDirectory 'train-config.toml'
    Copy-Item -LiteralPath $trainingConfig -Destination $configSnapshot
    if ($FaceCrops) {
        $faceSnapshot = Join-Path $runDirectory 'face-crops.json'
        Copy-Item -LiteralPath $faceManifest -Destination $faceSnapshot
        $noiseLimit = if ($Smoke -and -not $PSBoundParameters.ContainsKey('FaceMaxNoise')) { 1.0 } else { $FaceMaxNoise }
        $culture = [Globalization.CultureInfo]::InvariantCulture
        $trainerArguments += @('--face_crops', $faceSnapshot, '--face_loss_weight', $FaceLossWeight.ToString($culture),
            '--face_max_noise', $noiseLimit.ToString($culture))
        if ($useArcFace) {
            $identitySnapshot = Join-Path $runDirectory 'arcface-targets.safetensors'
            Copy-Item -LiteralPath $identityTargets -Destination $identitySnapshot
            $trainerArguments += @('--arcface_weights', $identityWeights, '--arcface_targets', $identitySnapshot,
                '--arcface_weight', $ArcFaceWeight.ToString($culture))
        }
    }
    $arguments = @(
        '-m', 'accelerate.commands.launch',
        '--num_machines', '1', '--num_processes', '1', '--num_cpu_threads_per_process', '1',
        '--mixed_precision', 'bf16', '--dynamo_backend', 'no'
    ) + $trainerArguments + @(
        '--config_file', $configSnapshot,
        '--dit', $TryOnDiT, '--vae', $TryOnVae, '--text_encoder', $TryOnTextEncoder,
        '--dataset_config', $datasetConfig, '--output_dir', $runDirectory, '--output_name', $RunName
    ) + $overrides
    [ordered]@{
        prepared_directory = $prepared
        command_arguments = $arguments
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $runDirectory 'invocation.json') -Encoding UTF8

    Invoke-TryOnPython $arguments
    $adapter = Join-Path $runDirectory "$RunName.safetensors"
    Assert-TryOnFiles @($adapter)
    Write-Host "Saved LoRA: $adapter"
}
finally {
    $lock.Dispose()
}
