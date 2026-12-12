#!/usr/bin/env bash
# playlist-miner in Docker (bash: Linux, macOS, Git Bash). Settings come from
# config.env next to this script (copy config.example.env). The library is
# mounted read-only; only its mined-playlists folder is writable.
#
#   mine.sh <command> ...       models on the NVIDIA GPU when GPU_TORCH is set:
#                               GPU PyTorch (~4.5 GB) is installed once into that
#                               folder; nothing goes into Docker's own disk.
#                               Without GPU_TORCH it runs on the CPU.
#   mine.sh cpu <command> ...   force the CPU (starts ~10 s faster)
#   add -o to open the command's text result (list, report or playlist) in $EDITOR,
#   -b to open its HTML page (try-these list, crowd or build report) in the default browser
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Git Bash would rewrite container paths like /music into Windows paths.
export MSYS_NO_PATHCONV=1

# Docker on Windows wants Windows paths; elsewhere paths are used as they are.
hostpath() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }

# --- settings: KEY=value lines; '#' comments. Parsed, not sourced, so
# backslashes in Windows paths (G:\musics) are kept.
cfg="$here/config.env"
[ -f "$cfg" ] || { echo "Missing config.env: copy config.example.env and edit it." >&2; exit 1; }
MUSIC="" MODELS="" HF="" GPU_TORCH="" LB_USER="" LB_TOKEN="" IGNORE_FILE=""
while IFS='=' read -r k v; do
    case "$k" in ''|\#*) continue ;; esac
    v="${v%$'\r'}"; v="${v%\"}"; v="${v#\"}"
    case "$k" in MUSIC|MODELS|HF|GPU_TORCH|LB_USER|LB_TOKEN|IGNORE_FILE) printf -v "$k" '%s' "$v" ;; esac
done < "$cfg"

out="$MUSIC/mined-playlists"
case "$MUSIC" in *\\*) out="$MUSIC\\mined-playlists" ;; esac
mkdir -p "$(command -v cygpath >/dev/null 2>&1 && cygpath -u "$out" || printf '%s' "$out")"
app="$(hostpath "$here")"
marker="$here/data/open-after.txt"
rm -f "$marker"

# --- cpu / gpu
use_gpu=0; [ -n "$GPU_TORCH" ] && use_gpu=1
if [ "${1:-}" = cpu ]; then use_gpu=0; shift
elif [ "${1:-}" = gpu ]; then shift; fi
extra=()
if [ "$use_gpu" = 1 ]; then
    gt_local="$(command -v cygpath >/dev/null 2>&1 && cygpath -u "$GPU_TORCH" || printf '%s' "$GPU_TORCH")"
    if [ ! -f "$gt_local/.installed" ]; then
        mkdir -p "$gt_local"
        echo "Installing GPU PyTorch into $GPU_TORCH: about 4.5 GB, a few minutes, once..."
        # pip's temporary files go to the same folder (TMPDIR), so Docker's disk does not grow.
        # Trimmed: triton, cuSOLVER, NVRTC and cuDNN's engines are unused (deep.py switches
        # cuDNN off). cu128 builds cover Blackwell and older NVIDIA cards.
        cudnn=""
        for l in adv engines_precompiled engines_runtime_compiled cnn ops heuristic; do cudnn+=" nvidia/cudnn/lib/libcudnn_$l.so.9"; done
        docker run --rm -e TMPDIR=/gpu/.tmp -v "$GPU_TORCH:/gpu" --entrypoint sh playlist-miner -c \
            "mkdir -p /gpu/.tmp && pip install -q --no-cache-dir --root-user-action=ignore --target /gpu/site torch \
             --index-url https://download.pytorch.org/whl/cu128 && cd /gpu/site && rm -rf triton nvidia/cusolver nvidia/cuda_nvrtc bin \
             && rm -f$cudnn && rm -rf /gpu/.tmp && touch /gpu/.installed" \
            || { echo "GPU PyTorch install failed; delete $GPU_TORCH and try again." >&2; exit 1; }
    fi
    extra=(--gpus all -v "$GPU_TORCH:/gpu:ro" -e PYTHONPATH=/gpu/site)
fi

# --- run. The fixed name stops two runs at once (they would deadlock on the database).
# LB_TOKEN is passed by name only, so its value never appears on a command line.
export LB_TOKEN
docker run --rm --init --name playlist-miner-run "${extra[@]}" \
    -e "LB_USER=$LB_USER" -e LB_TOKEN -e "IGNORE_FILE=$IGNORE_FILE" \
    -e "HOST_APP=$app" -e "HOST_OUT=$out" -e "HOST_MUSIC=$MUSIC" \
    -v "$MUSIC:/music:ro" -v "$out:/out" -v "$MODELS:/models:ro" -v "$HF:/hf" -v "$app:/app" \
    playlist-miner "$@"
rc=$?

# --- -o / -b: the command listed what to open. HTML pages open in the default
# browser; text in $EDITOR (else the default app).
if [ -f "$marker" ]; then
    mapfile -t files < <(tr -d '\r' < "$marker"); rm -f "$marker"
    for file in "${files[@]}"; do
        [ -n "$file" ] || continue
        if [ -n "${EDITOR:-}" ] && [ "${file%.html}" = "$file" ]; then $EDITOR "$file"
        elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$file"
        elif command -v open >/dev/null 2>&1; then open "$file"
        else cmd.exe /c start "" "$file"; fi
    done
fi
exit $rc
