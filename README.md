# playlist-miner

Makes playlists from your own music library. It keeps a local database of every
song (tags, audio analysis, ListenBrainz plays, MusicBrainz genre tags) and
builds playlists from it: by sound, style, mood, tempo, era, your listening, and
from public playlists other people made. Runs entirely in Docker and never
modifies your music files.

How it works, in detail: [docs/how-it-works.md](docs/how-it-works.md).

## Technical TL;DR

1. **scan**: mutagen reads tags (artist, title, MusicBrainz IDs, ISRC, RATING...)
   into SQLite, skipping paths listed in an ignore file (`.minerignore`). Moved, renamed, re-tagged
   or flac→mp3-converted files are recognised (file name, MBID, ISRC, artist +
   title, each with length within 2 s) and keep their analysis.
2. **enrich**: ListenBrainz play counts for the configured user, and
   MusicBrainz community genre tags per recording / release group / artist.
3. **analyze** (once per song, CPU): the middle 2 minutes are decoded
   (soundfile seeks straight there; Docker reads Windows drives slowly).
   Essentia DSP gives tempo, key and loudness. **Discogs-EffNet** (ONNX, a CNN
   trained on Discogs) turns 3-second mel-spectrogram patches into a 1280-d
   sound embedding plus 400 style scores; small heads on that embedding give
   moods (happy, sad, relaxed, aggressive, party...), danceability,
   voice/instrumental and MTG-Jamendo themes.
4. **deep** (once per song, GPU by default): the middle 30 s go through
   **CLAP** (`laion/larger_clap_general`), which embeds audio and text in one
   space, so "sad piano ballad" can be compared with songs; and **MAEST**
   (a Discogs-trained audio transformer) for 519 finer styles. Audio is
   analysed at its own level (no gain, no clipping).
5. **build**: similarity = EffNet + CLAP embeddings. k-means (seeded with last
   build's centroids, so groups stay stable) gives the Sound playlists that
   cover the whole library; MAEST + MusicBrainz tags give Style; the mood heads
   give Mood/Tempo; CLAP text prompts from `vibes.txt` give Vibe; plays give
   You/Radio. Every playlist is ordered as a chain of nearest neighbours by
   sound, tempo (half/double aware) and Camelot key, keeping artists apart.
6. **find / radio / crowd / recommend**: CLAP text search; nearest songs to a
   seed; theme playlists scored on public-playlist votes (each playlist
   weighted by how on-theme its content is), MusicBrainz tags, MAEST styles,
   CLAP fit and RATING; and "try these" suggestions for songs you don't own
   (public playlists, ListenBrainz co-listening and recommendations).

Everything runs in Docker with the library mounted read-only; large files
(models, GPU PyTorch) live in host folders, never in Docker's own disk.

## Setup

1. Copy `config.example.env` to `config.env` and set the music folder, a models
   folder, a Hugging Face cache folder (CLAP and MAEST, ~1.1 GB, downloaded on
   first use), a folder for GPU PyTorch (~4.5 GB, used by default when set;
   leave empty for CPU only) and (optionally) your ListenBrainz user name.
2. Download the models (about 26 MB) into the models folder. In Git Bash:

       cd /path/to/models/essentia
       for rel in $(cat /path/to/playlist-miner/models.txt); do for ext in onnx json; do
         curl -sfLO "https://essentia.upf.edu/models/$rel.$ext"; done; done

3. Build the image (~1.6 GB, CPU-only PyTorch): `docker build -t playlist-miner .`
4. `mine update`. The first run analyses every song: about 2 songs/s for
   `analyze`, 0.8 songs/s for `deep`. Later runs only analyse new songs;
   moved, renamed and converted files keep their analysis.

## Commands

Run `mine.ps1` (PowerShell) or `mine.sh` (bash: Linux, macOS, Git Bash); both read
`config.env`. Below, `mine` stands for either (see the shortcut at the end).

    mine update                       scan + enrich + analyze + deep + build: the usual command
    mine find "sad piano for late night" "warm bossa nova"   songs matching descriptions (offline)
    mine radio "song title"           songs that sound like one song
    mine crowd "rainy day" "city pop" theme playlists from public playlists + your tags/sound (--size N)
    mine recommend                    refresh the "try these" list (data/recommendations.md)
    mine stats                        what the database knows

With `GPU_TORCH` set in `config.env`, the models run on the NVIDIA GPU. The
first run installs GPU PyTorch (~4.5 GB) into that folder; nothing is added to
Docker's disk. It adds ~10 s of startup; `mine cpu <command>` skips the GPU.

Reports are written twice: as text for the terminal and as a self-contained
HTML page (filter box, sortable columns, links; works offline) for previewing:
`data/recommendations.html`, `data/reports/crowd - <theme>.html`,
`data/reports/build.html`.

- `-o` opens the command's text result in `$EDITOR` (the try-these list, the
  crowd/build report, or the playlist for `find`/`radio`);
- `-b` opens its HTML page in the default browser (falls back to the text file
  for commands without a page). Both can be combined.

Messages show Windows paths (the launcher passes the mount locations in).

The steps of `update` also run alone: `scan`, `enrich`, `analyze`
(`--retry-failed`, `--workers N`), `deep` (`--workers N --threads N`),
`build` (`--dry-run`).

Vibe playlists are defined in `vibes.txt`, one `Name | description` per line.
Edit it and run `mine build`.

## Output

Playlists go to `mined-playlists` in the music folder, with relative paths so
they keep working on a synced phone. Names start with a family:

| Prefix | |
|---|---|
| Sound | the whole library grouped by how it sounds |
| Style | Discogs styles heard in the audio (Synthwave, City Pop, Shoegaze, ...) |
| Mood | happy, sad, relaxed, aggressive, party, acoustic, instrumental, danceable |
| Vibe | your descriptions in `vibes.txt`: dreamy, late night drive, sad piano, ... |
| Tempo | workout, wind down, focus |
| Era | decades |
| You | on repeat, hidden gems, forgotten favourites (needs ListenBrainz) |
| Radio | songs like your most played ones, or any song via `radio` |
| Find | from `find` |
| Crowd | from `crowd` |

Playlist sizes follow the music; songs are ordered so each one flows into the
next (similar sound, tempo and key).

**Auto playlists start with `~ `** and are refilled on every `update`/`build`.
To keep one, remove the `~ ` from its name (or copy it under another name):
it is never refilled again, though moved or converted songs in it are still
followed. Crowd, Find and `radio` playlists have no prefix and are never
refilled. Sound groups stay stable between runs, so their names rarely change. Reports go to
`data/reports/`.

## foobar2000 panel

`foobar/mined-playlists-panel.js` is a JScript Panel 3 script (foobar2000 2.x,
64-bit) that lists the playlist folder in a panel. Click a playlist to open it
in foobar (or switch to it). Playlists opened from the panel are reloaded when
their file changes (e.g. after `update`), and `~ ` ones are closed when their
file disappears; other foobar playlists are never touched. Right-click: open all
`~ ` playlists, refresh, close the ones it opened.

Setup: enable layout editing (View > Layout), add a **JScript Panel 3** element,
right-click it > Configure, and replace the script with:

    // ==PREPROCESSOR==
    // @name "Mined playlists"
    // @import "%fb2k_component_path%helpers.txt"
    // @import "C:\path\to\playlist-miner\foobar\mined-playlists-panel.js"
    // ==/PREPROCESSOR==

The folder is the panel property `MINED.FOLDER`.

## Removing it

A short `mine` command saves typing:
`function mine { & "C:\path\to\playlist-miner\mine.ps1" @args }` in `$PROFILE`
(bash: `alias mine=/path/to/playlist-miner/mine.sh`).

Delete this folder, the models, HF and GPU_TORCH folders, then `docker rmi playlist-miner`.
Generated playlists are in `mined-playlists`.
