#!/usr/bin/env bash
# One-time setup for playlist-miner (bash: Linux, macOS, Git Bash). Safe to run again.
#
#   1. checks Docker (and an NVIDIA GPU, optional)
#   2. creates config.env by asking a few questions (skipped if it exists)
#   3. downloads the Essentia models listed in models.txt (~26 MB)
#   4. builds the Docker image (~1.6 GB)
#
# CLAP/MAEST (~1.1 GB) download on first use; GPU PyTorch (~4.5 GB) installs on
# the first GPU run. Both go to the folders chosen here, not into Docker.
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Git Bash: path translation is turned off only for docker (MSYS_NO_PATHCONV=1
# per command); native tools like curl.exe still need it for /tmp/... paths.
native() { if command -v cygpath >/dev/null 2>&1; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
local_path() { if command -v cygpath >/dev/null 2>&1; then cygpath -u "$1"; else printf '%s' "$1"; fi; }
ask() { local v; read -r -p "$1${2:+ [$2]}: " v; v="${v%\"}"; v="${v#\"}"; printf '%s' "${v:-${2:-}}"; }

echo "== 1/4 Checking requirements"
command -v docker >/dev/null 2>&1 || { echo "Docker is not installed: https://docs.docker.com/get-docker/" >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is installed but not running: start it and run setup again." >&2; exit 1; }
echo "  Docker: ok"
has_gpu=0; command -v nvidia-smi >/dev/null 2>&1 && has_gpu=1
[ $has_gpu = 1 ] && echo "  NVIDIA GPU: found (optional, used for the larger models)" \
                 || echo "  NVIDIA GPU: not found (fine: everything runs on the CPU)"

cfg="$here/config.env"
echo "== 2/4 Settings (config.env)"
if [ -f "$cfg" ]; then
    echo "  config.env exists; keeping it. Delete it to answer the questions again."
else
    music=""
    while [ -z "$music" ] || [ ! -d "$(local_path "$music")" ]; do
        music="$(ask "  Music folder (the real folder, not a symlink)" "")"
    done
    base="$(ask "  Folder for models and caches (needs ~1.2 GB, ~6 GB with GPU)" "$(native "$here/models")")"
    sep="/"; case "$base" in *\\*) sep="\\" ;; esac
    gpu=""
    if [ $has_gpu = 1 ]; then
        case "$(ask "  Use the NVIDIA GPU for the larger models? (y/n)" y)" in y*|Y*) gpu="$base${sep}gpu-torch" ;; esac
    fi
    ignore="$(ask "  Ignore file in the music folder (paths scan skips)" ".minerignore")"
    lb_user="$(ask "  ListenBrainz user name (optional, for play counts)" "")"
    lb_token="$(ask "  ListenBrainz user token (optional, listenbrainz.org/settings)" "")"
    {
        echo "# playlist-miner settings (git-ignored: personal paths and the ListenBrainz token)"
        echo "MUSIC=$music"
        echo "MODELS=$base${sep}essentia"
        echo "HF=$base${sep}hf"
        echo "GPU_TORCH=$gpu"
        echo "IGNORE_FILE=$ignore"
        echo "LB_USER=$lb_user"
        echo "LB_TOKEN=$lb_token"
    } > "$cfg"
    echo "  wrote config.env"
fi
MODELS="" HF=""
while IFS='=' read -r k v; do
    case "$k" in MODELS|HF) v="${v%$'\r'}"; printf -v "$k" '%s' "${v//\"/}" ;; esac
done < "$cfg"

echo "== 3/4 Essentia models -> $MODELS"
models="$(local_path "$MODELS")"; mkdir -p "$models" "$(local_path "$HF")"
got=0
for rel in $(cat "$here/models.txt"); do
    for ext in onnx json; do
        dest="$models/${rel##*/}.$ext"
        [ -f "$dest" ] && continue
        curl -sfL -o "$dest" "https://essentia.upf.edu/models/$rel.$ext" \
            || { echo "  download failed: $rel.$ext (check the connection and run setup again)" >&2; rm -f "$dest"; exit 1; }
        got=$((got + 1))
    done
done
echo "  $got files downloaded ($(ls "$models" | wc -l) present)"

echo "== 4/4 Building the Docker image (first time: a few minutes)"
MSYS_NO_PATHCONV=1 docker build -t playlist-miner "$(native "$here")"

echo
echo "Done. Next:"
echo "  ./mine.sh update      analyse the library and build playlists (first run: ~1 h for 4,500 songs)"
echo "  ./mine.sh find \"rainy night piano\" -o"
echo "  ./mine.sh -h          all commands"
echo "Tip: alias mine=\"$here/mine.sh\""
