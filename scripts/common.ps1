$TryOnRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$TryOnPython = Join-Path $TryOnRoot '.venv\Scripts\python.exe'
$TryOnDiT = Join-Path $TryOnRoot 'models\flux-2-klein-base-4b.safetensors'
$TryOnVae = Join-Path $TryOnRoot 'models\ae.safetensors'
$TryOnTextEncoder = Join-Path $TryOnRoot 'models\text_encoder\model-00001-of-00002.safetensors'
$TryOnTextShardTwo = Join-Path $TryOnRoot 'models\text_encoder\model-00002-of-00002.safetensors'
$TryOnHubCache = Join-Path $TryOnRoot 'models\.cache\hub'

function Get-TryOnPath {
    param([Parameter(Mandatory)][string]$Path)

    if (-not [IO.Path]::IsPathRooted($Path)) {
        $Path = Join-Path $TryOnRoot $Path
    }
    [IO.Path]::GetFullPath($Path)
}

function Assert-TryOnFiles {
    param([Parameter(Mandatory)][string[]]$Paths)

    $missing = @($Paths | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
    if ($missing.Count -gt 0) {
        throw "Required files are missing: $($missing -join ', ')"
    }
}

function Invoke-TryOnPython {
    param([Parameter(Mandatory)][string[]]$Arguments)

    Assert-TryOnFiles @($TryOnPython)
    $previousEncoding = $env:PYTHONIOENCODING
    $previousHubCache = $env:HF_HUB_CACHE
    $previousHubOffline = $env:HF_HUB_OFFLINE
    try {
        $env:PYTHONIOENCODING = 'utf-8'
        $tokenizerRef = Join-Path $TryOnHubCache 'models--Qwen--Qwen3-4B\refs\main'
        if (Test-Path -LiteralPath $tokenizerRef -PathType Leaf) {
            $env:HF_HUB_CACHE = $TryOnHubCache
            $env:HF_HUB_OFFLINE = '1'
        }
        & $TryOnPython @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Python exited with code $LASTEXITCODE while running $($Arguments[1])."
        }
    }
    finally {
        $env:PYTHONIOENCODING = $previousEncoding
        $env:HF_HUB_CACHE = $previousHubCache
        $env:HF_HUB_OFFLINE = $previousHubOffline
    }
}

function Open-TryOnCacheLock {
    param([Parameter(Mandatory)][string]$PreparedDirectory)

    $lockPath = Join-Path $PreparedDirectory '.train-cache.lock'
    try {
        [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    }
    catch [IO.IOException] {
        throw "Cannot lock the training cache at $lockPath. Check for another caching or training process. $($_.Exception.Message)"
    }
}

function Assert-TryOnCache {
    param(
        [Parameter(Mandatory)][string]$PreparedDirectory,
        [ValidateSet('Latents', 'Text')][string[]]$Kinds
    )

    $manifest = Join-Path $PreparedDirectory 'train.jsonl'
    $cacheDir = Join-Path $PreparedDirectory 'cache\train'
    Assert-TryOnFiles @($manifest)
    $ids = @(Get-Content -LiteralPath $manifest -Encoding UTF8 | ForEach-Object {
        $sample = ConvertFrom-Json -InputObject $_
        [IO.Path]::GetFileNameWithoutExtension($sample.image_path)
    })
    if ($ids.Count -eq 0) {
        throw "The training manifest is empty: $manifest"
    }
    if (-not (Test-Path -LiteralPath $cacheDir -PathType Container)) {
        throw "Training cache missing. Run scripts\cache.ps1 for $PreparedDirectory."
    }
    $suffixes = @{ Latents = '_0768x1024_f2k4b.safetensors'; Text = '_f2k4b_te.safetensors' }
    $filters = @{ Latents = '*_f2k4b.safetensors'; Text = '*_f2k4b_te.safetensors' }
    foreach ($kind in $Kinds) {
        $entries = @{}
        foreach ($file in Get-ChildItem -LiteralPath $cacheDir -File -Filter $filters[$kind]) {
            $entries[$file.Name] = $file.Length
        }
        $missing = @($ids | Where-Object { $entries["$_$($suffixes[$kind])"] -le 8 })
        if ($missing.Count -gt 0 -or $entries.Count -ne $ids.Count) {
            throw "$kind cache mismatch in $cacheDir. Expected $($ids.Count) files, found $($entries.Count), with $($missing.Count) missing or empty. Rerun scripts\cache.ps1 for this dataset."
        }
        Write-Host "$kind cache: $($ids.Count) training items."
    }
}
