<#
.SYNOPSIS
    Resumable 512MB overnight BetterZip benchmark runner (RTX 4070 SUPER + Intel AI Boost NPU).
.EXAMPLE
    .\scripts\run_512mb_overnight.ps1 -Model "Qwen/Qwen2.5-Coder-0.5B"
    .\scripts\run_512mb_overnight.ps1 -Model "Qwen/Qwen2.5-Coder-1.5B"
#>
param(
    [string]$Model = "Qwen/Qwen2.5-Coder-0.5B",
    [string]$DataDir = "data\full",
    [string]$OutDir = "reports\full_512mb",
    [int]$S1BatchSize = 64,
    [int]$LoRASteps = 300,
    [switch]$SkipGenerate
)

$ErrorActionPreference = "Stop"
$Py = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Missing .venv! Run uv venv setup first."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path "$OutDir\archives" | Out-Null

if (-not $SkipGenerate) {
    Write-Host "=== [1/3] Generating 4 x 512MB Arenas in $DataDir ===" -ForegroundColor Cyan
    & $Py -m betterzip.cli prepare-data --size full --out $DataDir
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$manifest = Get-Content "$DataDir\manifest.json" -Raw | ConvertFrom-Json

foreach ($arenaProp in $manifest.PSObject.Properties) {
    $arena = $arenaProp.Name
    $info = $arenaProp.Value
    $inFile = $info.path
    $prep = $info.preprocess_default
    Write-Host "`n=== [2/3] Arena: $arena (prep=$prep) ===" -ForegroundColor Yellow

    foreach ($codec in @("zstd", "lzma2", "s4", "s3", "s1", "s2")) {
        $dev = if ($codec -in @("zstd", "lzma2")) { "cpu" } else { "cuda" }
        $preset = if ($codec -eq "s4") { "full" } elseif ($codec -eq "s3") { "medium" } else { "slice" }
        $arc = "$OutDir\archives\${arena}_${codec}.bzip"
        $rec = "$OutDir\archives\${arena}_${codec}.restored"

        Write-Host "-> Compressing [$arena / $codec] ..."
        & $Py -m betterzip.cli compress $inFile $arc --codec $codec --preprocess $prep --device $dev --model $Model --preset $preset --batch-size $S1BatchSize --lora-steps $LoRASteps --resume
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

        Write-Host "-> Decompressing & Verifying SHA-256 [$arena / $codec] ..."
        & $Py -m betterzip.cli decompress $arc $rec --device $dev --resume
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Remove-Item -Force -ErrorAction SilentlyContinue $rec
    }
}

Write-Host "`n=== [3/3] 512MB Overnight Run Complete! ===" -ForegroundColor Green
