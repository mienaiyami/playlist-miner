<#
playlist-miner in Docker (PowerShell). Settings come from config.env next to
this script (copy config.example.env). The library is mounted read-only; only
its mined-playlists folder is writable.

  mine.ps1 <command> ...       models on the NVIDIA GPU when GPU_TORCH is set:
                               GPU PyTorch (~4.5 GB) is installed once into that
                               folder; nothing goes into Docker's own disk.
                               Without GPU_TORCH it runs on the CPU.
  mine.ps1 cpu <command> ...   force the CPU (starts ~10 s faster)
  add -o to open the command's text result (list, report or playlist) in $env:EDITOR,
  -b to open its HTML page (try-these list, crowd or build report) in the default browser
#>
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot

# --- settings: KEY=value lines; '#' comments; values used verbatim (backslashes kept)
$cfgFile = Join-Path $here 'config.env'
if (-not (Test-Path -LiteralPath $cfgFile)) {
    Write-Error 'Missing config.env: copy config.example.env and edit it.'
    exit 1
}
$cfg = @{}
foreach ($line in Get-Content -LiteralPath $cfgFile -Encoding utf8) {
    if ($line -match '^\s*(#|$)') { continue }
    $k, $v = $line -split '=', 2
    $cfg[$k.Trim()] = "$v".Trim().Trim('"')
}
$music = $cfg['MUSIC']; $gpuTorch = $cfg['GPU_TORCH']
$out = Join-Path $music 'mined-playlists'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$marker = Join-Path $here 'data\open-after.txt'
Remove-Item -LiteralPath $marker -ErrorAction SilentlyContinue

# --- cpu / gpu
$rest = @($args)
$useGpu = [bool]$gpuTorch
if ($rest.Count -and $rest[0] -in 'cpu', 'gpu') {
    $useGpu = $rest[0] -eq 'gpu' -and [bool]$gpuTorch
    $rest = @($rest | Select-Object -Skip 1)
}
$extra = @()
if ($useGpu) {
    if (-not (Test-Path -LiteralPath (Join-Path $gpuTorch '.installed'))) {
        New-Item -ItemType Directory -Force -Path $gpuTorch | Out-Null
        Write-Host "Installing GPU PyTorch into ${gpuTorch}: about 4.5 GB, a few minutes, once..."
        # pip's temporary files go to the same folder (TMPDIR), so Docker's disk does not grow.
        # Trimmed: triton, cuSOLVER, NVRTC and cuDNN's engines are unused (deep.py switches
        # cuDNN off). cu128 builds cover Blackwell and older NVIDIA cards.
        $cudnn = 'adv engines_precompiled engines_runtime_compiled cnn ops heuristic' -split ' ' |
            ForEach-Object { "nvidia/cudnn/lib/libcudnn_$_.so.9" }
        $install = "mkdir -p /gpu/.tmp && pip install -q --no-cache-dir --root-user-action=ignore --target /gpu/site torch " +
            "--index-url https://download.pytorch.org/whl/cu128 && cd /gpu/site && rm -rf triton nvidia/cusolver nvidia/cuda_nvrtc bin " +
            "&& rm -f $($cudnn -join ' ') && rm -rf /gpu/.tmp && touch /gpu/.installed"
        docker run --rm -e TMPDIR=/gpu/.tmp -v "${gpuTorch}:/gpu" --entrypoint sh playlist-miner -c $install
        if ($LASTEXITCODE) { Write-Error "GPU PyTorch install failed; delete $gpuTorch and try again."; exit 1 }
    }
    $extra = @('--gpus', 'all', '-v', "${gpuTorch}:/gpu:ro", '-e', 'PYTHONPATH=/gpu/site')
}

# --- run. The fixed name stops two runs at once (they would deadlock on the database).
# LB_TOKEN is passed by name only, so its value never appears on a command line.
$env:LB_TOKEN = $cfg['LB_TOKEN']
docker run --rm --init --name playlist-miner-run @extra `
    -e "LB_USER=$($cfg['LB_USER'])" -e LB_TOKEN -e "IGNORE_FILE=$($cfg['IGNORE_FILE'])" `
    -e "HOST_APP=$here" -e "HOST_OUT=$out" -e "HOST_MUSIC=$music" `
    -v "${music}:/music:ro" -v "${out}:/out" -v "$($cfg['MODELS']):/models:ro" -v "$($cfg['HF']):/hf" -v "${here}:/app" `
    playlist-miner @rest
$rc = $LASTEXITCODE
Remove-Item Env:LB_TOKEN -ErrorAction SilentlyContinue

# --- -o / -b: the command listed what to open. HTML pages open in the default
# browser; text in $EDITOR (else the default app).
if (Test-Path -LiteralPath $marker) {
    $files = Get-Content -Encoding utf8 -LiteralPath $marker | Where-Object { $_.Trim() }
    Remove-Item -LiteralPath $marker
    foreach ($file in $files) {
        if ($env:EDITOR -and $file -notlike '*.html') { & $env:EDITOR $file } else { Invoke-Item -LiteralPath $file }
    }
}
exit $rc
