@echo off
rem Copy to config.cmd (git-ignored) and fill in.
rem MUSIC: the music library. Use the real folder if yours is a junction/symlink.
set MUSIC=C:\path\to\music
rem MODELS: folder for the Essentia models listed in models.txt.
set MODELS=C:\path\to\models\essentia
rem HF: Hugging Face model cache (CLAP and MAEST, ~1.1 GB, downloaded on first run).
set HF=C:\path\to\models\hf
rem GPU_TORCH: folder for GPU PyTorch (~4.5 GB, installed on first run). Set it to run the
rem models on an NVIDIA GPU by default; leave it empty for CPU only.
set GPU_TORCH=C:\path\to\pm-gpu-torch
rem LB_USER: your ListenBrainz user name (empty to skip play counts).
set LB_USER=
