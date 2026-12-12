@echo off
rem playlist-miner in Docker. Settings come from config.cmd (copy config.example.cmd).
rem The library is mounted read-only; only its mined-playlists folder is writable.
rem   mine.cmd <command> ...       runs with the models on the NVIDIA GPU when GPU_TORCH
rem                                is set in config.cmd: GPU PyTorch (~4.5 GB) is installed
rem                                once into that folder; nothing goes into Docker's disk.
rem                                Without GPU_TORCH it runs on the CPU.
rem   mine.cmd cpu <command> ...   force the CPU (starts ~10 s faster, models ~8x slower)
rem   add -o to open the command's result (list, report or playlist) in %EDITOR%
setlocal
if not exist "%~dp0config.cmd" (echo Missing config.cmd: copy config.example.cmd and edit it. & exit /b 1)
call "%~dp0config.cmd"
if not exist "%MUSIC%\mined-playlists" mkdir "%MUSIC%\mined-playlists"
set "ARGS=%*"
set "EXTRA="
rem Host paths of the mounts, so messages show paths that open on Windows.
set "APPDIR=%~dp0"
set "APPDIR=%APPDIR:~0,-1%"
if exist "%~dp0data\open-after.txt" del "%~dp0data\open-after.txt"
if /i "%~1"=="cpu" (set "ARGS=%ARGS:~4%" & goto run)
if /i "%~1"=="gpu" set "ARGS=%ARGS:~4%"
if not "%GPU_TORCH%"=="" goto gpu

:run
rem The fixed container name stops two runs at once (they would deadlock on the database).
docker run --rm --init --name playlist-miner-run %EXTRA% -e LB_USER=%LB_USER% -e LB_TOKEN -e "HOST_APP=%APPDIR%" -e "HOST_OUT=%MUSIC%\mined-playlists" -e "HOST_MUSIC=%MUSIC%" -v "%MUSIC%:/music:ro" -v "%MUSIC%\mined-playlists:/out" -v "%MODELS%:/models:ro" -v "%HF%:/hf" -v "%~dp0.:/app" playlist-miner %ARGS%
set RC=%errorlevel%
if exist "%~dp0data\open-after.txt" call :open
exit /b %RC%

:open
rem The command marked its main output (-o): open it in %EDITOR%, else the default app.
rem PowerShell reads the UTF-8 path, so non-ASCII file names work.
powershell -NoProfile -Command "$m = '%~dp0data\open-after.txt'; $f = (Get-Content -Raw -Encoding utf8 -LiteralPath $m).Trim(); Remove-Item -LiteralPath $m; if ($env:EDITOR) { & $env:EDITOR $f } else { Invoke-Item -LiteralPath $f }"
exit /b 0

:gpu
if exist "%GPU_TORCH%\.installed" goto gpurun
if not exist "%GPU_TORCH%" mkdir "%GPU_TORCH%"
echo Installing GPU PyTorch into %GPU_TORCH%: about 4.5 GB, a few minutes, once...
rem pip's temporary files go to the same folder (TMPDIR), so Docker's disk does not grow.
rem Trimmed: triton, cuSOLVER, NVRTC and cuDNN's engines are unused (deep.py switches
rem cuDNN off). cu128 builds cover Blackwell and older NVIDIA cards.
docker run --rm -e TMPDIR=/gpu/.tmp -v "%GPU_TORCH%:/gpu" --entrypoint sh playlist-miner -c "mkdir -p /gpu/.tmp && pip install -q --no-cache-dir --root-user-action=ignore --target /gpu/site torch --index-url https://download.pytorch.org/whl/cu128 && cd /gpu/site && rm -rf triton nvidia/cusolver nvidia/cuda_nvrtc bin && rm -f nvidia/cudnn/lib/libcudnn_adv.so.9 nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9 nvidia/cudnn/lib/libcudnn_engines_runtime_compiled.so.9 nvidia/cudnn/lib/libcudnn_cnn.so.9 nvidia/cudnn/lib/libcudnn_ops.so.9 nvidia/cudnn/lib/libcudnn_heuristic.so.9 && rm -rf /gpu/.tmp && touch /gpu/.installed"
if errorlevel 1 (echo GPU PyTorch install failed; delete %GPU_TORCH% and try again. & exit /b 1)

:gpurun
set "EXTRA=--gpus all -v "%GPU_TORCH%:/gpu:ro" -e PYTHONPATH=/gpu/site"
call :run
exit /b %errorlevel%
