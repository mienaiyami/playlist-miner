<#
One-time setup for playlist-miner (PowerShell). Safe to run again.

  1. checks Docker (and an NVIDIA GPU, optional)
  2. creates config.env by asking a few questions (skipped if it exists)
  3. downloads the Essentia models listed in models.txt (~26 MB)
  4. builds the Docker image (~1.6 GB)

CLAP/MAEST (~1.1 GB) download on first use; GPU PyTorch (~4.5 GB) installs on
the first GPU run. Both go to the folders chosen here, not into Docker.
#>
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot

function Ask($prompt, $default) {
    $v = Read-Host "$prompt$(if ($default) { " [$default]" })"
    if ($v) { $v.Trim().Trim('"') } else { $default }
}

Write-Host "== 1/4 Checking requirements"
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "Docker is not installed. Install Docker Desktop: https://docs.docker.com/get-docker/" -ForegroundColor Red
    exit 1
}
docker info --format '{{.ServerVersion}}' *> $null
if ($LASTEXITCODE) { Write-Host "Docker is installed but not running: start Docker Desktop and run setup again." -ForegroundColor Red; exit 1 }
Write-Host "  Docker: ok"
$hasGpu = [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
Write-Host "  NVIDIA GPU: $(if ($hasGpu) { 'found (optional, used for the larger models)' } else { 'not found (fine: everything runs on the CPU)' })"

$cfgFile = Join-Path $here 'config.env'
Write-Host "== 2/4 Settings (config.env)"
if (Test-Path -LiteralPath $cfgFile) {
    Write-Host "  config.env exists; keeping it. Delete it to answer the questions again."
} else {
    do {
        $music = Ask "  Music folder (the real folder, not a shortcut/junction)" ""
    } until ($music -and (Test-Path -LiteralPath $music -PathType Container))
    $base = Ask "  Folder for models and caches (needs ~1.2 GB, ~6 GB with GPU)" (Join-Path $here 'models')
    $gpu = ''
    if ($hasGpu -and (Ask "  Use the NVIDIA GPU for the larger models? (y/n)" 'y') -match '^y') { $gpu = Join-Path $base 'gpu-torch' }
    $ignore = Ask "  Ignore file in the music folder (paths scan skips)" '.minerignore'
    $lbUser = Ask "  ListenBrainz user name (optional, for play counts)" ''
    $lbToken = Ask "  ListenBrainz user token (optional, listenbrainz.org/settings)" ''
    @(
        '# playlist-miner settings (git-ignored: personal paths and the ListenBrainz token)'
        "MUSIC=$music"
        "MODELS=$(Join-Path $base 'essentia')"
        "HF=$(Join-Path $base 'hf')"
        "GPU_TORCH=$gpu"
        "IGNORE_FILE=$ignore"
        "LB_USER=$lbUser"
        "LB_TOKEN=$lbToken"
    ) | Set-Content -LiteralPath $cfgFile -Encoding utf8
    Write-Host "  wrote config.env"
}
$cfg = @{}
foreach ($line in Get-Content -LiteralPath $cfgFile -Encoding utf8) {
    if ($line -match '^\s*(#|$)') { continue }
    $k, $v = $line -split '=', 2
    $cfg[$k.Trim()] = "$v".Trim().Trim('"')
}

Write-Host "== 3/4 Essentia models -> $($cfg['MODELS'])"
New-Item -ItemType Directory -Force -Path $cfg['MODELS'], $cfg['HF'] | Out-Null
$got = 0
foreach ($rel in (Get-Content (Join-Path $here 'models.txt')) -split '\s+' | Where-Object { $_ }) {
    foreach ($ext in 'onnx', 'json') {
        $dest = Join-Path $cfg['MODELS'] "$(Split-Path $rel -Leaf).$ext"
        if (Test-Path -LiteralPath $dest) { continue }
        Invoke-WebRequest -Uri "https://essentia.upf.edu/models/$rel.$ext" -OutFile $dest -UseBasicParsing
        $got++
    }
}
Write-Host "  $got files downloaded ($((Get-ChildItem $cfg['MODELS']).Count) present)"

Write-Host "== 4/4 Building the Docker image (first time: a few minutes)"
docker build -t playlist-miner $here
if ($LASTEXITCODE) { Write-Host "docker build failed." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "Done. Next:" -ForegroundColor Green
Write-Host "  .\mine.ps1 update      analyse the library and build playlists (first run: ~1 h for 4,500 songs)"
Write-Host "  .\mine.ps1 find `"rainy night piano`" -o"
Write-Host "  .\mine.ps1 -h          all commands"
Write-Host "Tip: add  function mine { & `"$here\mine.ps1`" @args }  to your `$PROFILE."
