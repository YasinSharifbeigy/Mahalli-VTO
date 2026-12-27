[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')][string]$RunName = 'tryon-r16-768x1024-prompts3',
    [ValidateSet('val', 'test')][string]$Split = 'test',
    [ValidateRange(1, 1000000)][int[]]$Steps,
    [ValidateRange(1, 1000000)][int]$Limit,
    [ValidateRange(0, 13)][int]$BlocksToSwap = 0
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'common.ps1')

if ($Split -eq 'test' -and (-not $Steps -or $Steps.Count -ne 1)) {
    throw 'For full test evaluation, pass exactly one checkpoint with -Steps.'
}
if ($Split -eq 'test' -and $Limit) {
    throw 'The final test uses every test case. Use -Limit with validation previews.'
}
if (-not $Steps) {
    $Steps = @(400, 600, 800, 1000)
}

$runDirectory = Join-Path (Join-Path $TryOnRoot 'runs') $RunName
$runMetadata = Join-Path $runDirectory 'invocation.json'
Assert-TryOnFiles @($runMetadata, $TryOnDiT, $TryOnVae, $TryOnTextEncoder, $TryOnTextShardTwo)
$run = Get-Content -LiteralPath $runMetadata -Raw -Encoding UTF8 | ConvertFrom-Json
$caseIndex = Join-Path $run.prepared_directory "$Split-index.csv"
Assert-TryOnFiles @($caseIndex)

$cases = @(Import-Csv -LiteralPath $caseIndex -Encoding UTF8)
if ($cases.Count -eq 0) {
    throw "No evaluation cases found in $caseIndex."
}
if ($Limit) {
    $cases = @($cases | Select-Object -First $Limit)
}

$checkpoints = [ordered]@{ base = $null }
foreach ($step in $Steps) {
    $file = Join-Path $runDirectory ('{0}-step{1:D8}.safetensors' -f $RunName, $step)
    Assert-TryOnFiles @($file)
    $checkpoints["step$step"] = $file
}

$arguments = @(
    '-m', 'musubi_tuner.flux_2_generate_image',
    '--model_version', 'klein-base-4b', '--dit', $TryOnDiT, '--vae', $TryOnVae, '--text_encoder', $TryOnTextEncoder,
    '--no_resize_control', '--image_size', '1024', '768', '--infer_steps', '50', '--guidance_scale', '4.0',
    '--device', 'cuda', '--attn_mode', 'sdpa', '--fp8_scaled', '--blocks_to_swap', "$BlocksToSwap",
    '--output_type', 'images'
)

$evaluationDir = Join-Path (Join-Path (Join-Path $TryOnRoot 'eval') $RunName) $Split
foreach ($tag in $checkpoints.Keys) {
    $checkpoint = $checkpoints[$tag]
    foreach ($case in $cases) {
        if ($case.case_id -notmatch '^\d+-\d+-\d+$') {
            throw "Invalid evaluation case ID: $($case.case_id)"
        }
        $outputDir = Join-Path (Join-Path $evaluationDir $tag) $case.case_id
        if (Test-Path -LiteralPath $outputDir) {
            $images = @(Get-ChildItem -LiteralPath $outputDir -File -Filter '*.png')
            if ($images.Count -eq 1 -and $images[0].Length -gt 8) {
                continue
            }
            if ($images.Count -gt 0) {
                throw "Unexpected generated outputs in $outputDir."
            }
        }
        Assert-TryOnFiles @($case.control_path_0, $case.control_path_1)
        $caseArguments = $arguments + @(
            '--control_image_path', $case.control_path_0, $case.control_path_1,
            '--prompt', $case.caption, '--seed', $case.seed, '--save_path', $outputDir
        )
        if ($checkpoint) {
            $caseArguments += @('--lora_weight', $checkpoint, '--lora_multiplier', '1.0')
        }
        Write-Host "Rendering $Split/$tag/$($case.case_id)"
        Invoke-TryOnPython $caseArguments
        if (@(Get-ChildItem -LiteralPath $outputDir -File -Filter '*.png').Count -ne 1) {
            throw "Expected one PNG in $outputDir."
        }
    }
}
Write-Host "Evaluation images: $evaluationDir"
