@echo off
rem playlist-miner in Docker. Settings come from config.cmd (copy config.example.cmd).
rem The library is mounted read-only; only its mined-playlists folder is writable.
setlocal
if not exist "%~dp0config.cmd" (echo Missing config.cmd: copy config.example.cmd and edit it. & exit /b 1)
call "%~dp0config.cmd"
if not exist "%MUSIC%\mined-playlists" mkdir "%MUSIC%\mined-playlists"
rem The fixed container name stops two runs at once (they would deadlock on the database).
docker run --rm --init --name playlist-miner-run -e LB_USER=%LB_USER% -v "%MUSIC%:/music:ro" -v "%MUSIC%\mined-playlists:/out" -v "%MODELS%:/models:ro" -v "%HF%:/hf" -v "%~dp0.:/app" playlist-miner %*
