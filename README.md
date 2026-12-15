# playlist-miner

**A local companion for your music library: it listens to every song, builds
playlists, finds music you're missing, and maps what you have.**

playlist-miner analyses each song in a music folder with audio AI models
(sound, style, mood, tempo, key), adds what your listening history and other
people's public playlists say about it, and turns that into plain `.m3u8`
playlists any player can open, a list of songs worth getting, and an offline
dashboard of the whole library. No media server is needed, nothing leaves the
machine except a few metadata lookups, and your music files are only ever read.

![Dashboard: sound map of the library with one song and its closest matches](docs/img/dashboard-explore.png)

## What it does

### Playlists

- **Sound groups** covering the whole library: every song lands in a group of
  songs that sound alike (e.g. "Indie Rock + Indie Pop (relaxed)"), and groups
  stay stable as you add music.
- **Style, Mood, Tempo** playlists from the audio analysis (Synthwave, City
  Pop, Shoegaze, sad, energetic, workout, focus ...), plus Era (decades) on
  request.
- **Vibes from your own words**: each entry under `[vibes]` in `settings.toml`
  ("Late Night Drive" = "dark retro synthwave with pulsing analog synthesizers")
  becomes a playlist. A vibe can also start from songs: your top-rated Gorillaz
  and Tame Impala plus the songs that fit them as a group.
- **`find "sad piano for late night"`**: a playlist from a description, offline.
- **`radio "song"`**: songs that sound like one song.
- **`crowd "anime"`**: public playlists on a theme (Deezer, ListenBrainz) used as
  votes, judged by their content rather than their titles, combined with your
  library's own tags, styles and sound, so niche songs no public list has get in.
- **Smooth ordering**: every playlist is ordered so each song flows into the next
  (sound, tempo, Camelot key, loudness), with no artist twice in a row.
- **You choose what gets built**: families, sizes and thresholds live in
  `settings.toml`; each playlist keeps only songs that score well, up to 150.
  Automatic playlists are refilled on every build; keep one by renaming it.

Playlists use relative paths, so they keep working on a phone or another PC
that syncs the same folder (tested with foobar2000 and Poweramp).

### Discover

- **"Try these"**: songs you don't own, ranked from songs you rated or play
  often (ListenBrainz co-listening) and from crowd themes, with MusicBrainz IDs
  and links to find them. Focus it on a theme, artist or song:
  `recommend "dreamy shoegaze"`.

### Explore

- **Dashboard** (`dashboard -b`, refreshed after every build): one offline page
  about the library: totals and tag health, a sound map of every song (similar
  songs sit together; click one for its ten nearest and how it changes through
  the song), a searchable song table, each playlist's make-up (tempo, energy,
  mood, keys, years, styles, artists, against your library), styles, moods,
  tempo, Camelot keys, release years, ratings, storage, and links to every
  report.
- **Storage report**: which FLACs could become MP3 to save space: FLACs made
  from a lossy source (spectrum check) and low-rated ones, with the space each
  group would save. It never changes files.

![A crowd run and a find run in the terminal](docs/img/terminal.png)

More in [the screenshots page](docs/screenshots.md): every dashboard tab, the
"try these", crowd, build and storage reports, and dark mode.

Status: a personal project, used daily on a library of ~4,800 songs. Runs on
Windows, Linux and macOS through Docker; the GPU path needs an NVIDIA card.

## Requirements

| | |
|---|---|
| **Docker** | Docker Desktop (Windows, macOS) or Docker Engine (Linux). Everything runs in a container; nothing else is installed on the system. |
| **Disk** | Docker image ~1.6 GB; models ~1.1 GB; optional GPU PyTorch ~4.5 GB (in a folder you choose); database + caches ~100 MB for 4,500 songs |
| **Memory** | The analysis uses ~5.6 GB with `--workers 6` (measured); fewer workers use less. The defaults (all cores but two) suit 16 GB+. |
| **GPU** (optional) | NVIDIA card with a recent driver, for ~8x faster model passes. Not needed: everything also runs on the CPU. |
| **Music** | A folder of FLAC/MP3/M4A/Ogg/Opus files. Tags matter: artist and title at least; MusicBrainz IDs (e.g. from [Picard](https://picard.musicbrainz.org/)) make matching exact. |
| **Network** | Only for the first setup, `crowd`, `recommend` and (optional) ListenBrainz play counts. `find`, `radio` and the analysis work offline once models are downloaded. |
| **Shell** | PowerShell (`*.ps1`) or bash (`*.sh`: Linux, macOS, Git Bash on Windows) |

## Quick start

```sh
git clone https://github.com/mienaiyami/playlist-miner
cd playlist-miner
./setup.ps1        # PowerShell;  or:  ./setup.sh
```

On Windows, use PowerShell 7 (`pwsh`), or allow local scripts once in Windows
PowerShell 5.1: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

`setup` checks Docker (and an NVIDIA GPU), asks for your music folder and where to
keep models, writes `config.env`, downloads the Essentia models (~26 MB) and builds
the Docker image. It is safe to run again.

Then:

```sh
./mine.ps1 update          # first run analyses every song: roughly 1 hour per 4,500 songs
./mine.ps1 find "rainy night piano" -b
./mine.ps1 crowd "city pop" -b
./mine.ps1 recommend -b
```

Playlists appear in `mined-playlists` inside your music folder. Later `update`s
only analyse new songs (about a minute, plus under a second per new song).

A shortcut saves typing: `function mine { & "C:\path\to\playlist-miner\mine.ps1" @args }`
in your PowerShell `$PROFILE`, or `alias mine=/path/to/playlist-miner/mine.sh`.
Below, `mine` stands for either launcher.

## Commands

    mine update                       scan + enrich + analyze + build: the usual command
    mine find "sad piano at night" "warm bossa nova"   playlists matching descriptions (offline)
    mine radio "song title"           songs that sound like one song
    mine crowd "rainy day" "city pop" theme playlists from public playlists + your library (--size N)
    mine recommend                    refresh the "try these" list (from songs you rated or play often)
    mine recommend "dreamy shoegaze"  suggestions around a theme; an artist or song from your library also works
    mine storage -b                   which FLACs could become MP3: lossy-source check + your ratings (changes nothing)
    mine dashboard -b                 library dashboard in the browser (also refreshed by every build)
    mine stats                        what the database knows
    mine -h                           all commands and options

- **`-b`** opens the command's HTML page in the browser (dashboard, try-these
  list, crowd, storage or build report); **`-o`** opens the text version (or the playlist for
  `find`/`radio`) in `$EDITOR`.
- **`cpu`** before a command skips the GPU, e.g. `mine cpu update` (starts ~10 s
  faster; the models run ~8x slower).
- The steps of `update` also run alone: `scan`, `enrich`, `analyze`
  (`--retry-failed`, `--workers N`), `build`
  (`--dry-run`). Fewer `--workers` use less memory.
- `mine build era` builds a family once even when it is off in `settings.toml`
  (no `~ ` prefix, not refilled).
- `--offline` uses saved web data only; `--refresh` fetches it again even if it
  is recent. Without internet, `crowd` and `recommend` fall back to saved copies
  automatically.

## Configuration (`config.env`)

| Key | Meaning |
|---|---|
| `MUSIC` | Music folder (use the real folder, not a symlink/junction). Mounted read-only. |
| `MODELS` | Folder for the Essentia models in `models.txt` |
| `HF` | Hugging Face cache for CLAP and MAEST (~1.1 GB, downloaded on first use) |
| `GPU_TORCH` | Folder for GPU PyTorch (~4.5 GB, installed on the first GPU run). Empty = CPU only. |
| `IGNORE_FILE` | File in the music folder listing paths to skip (default `.minerignore`; e.g. `.stignore` to reuse Syncthing's). Syntax close to `.gitignore`. |
| `LB_USER` | ListenBrainz user name, for play counts (optional) |
| `LB_TOKEN` | ListenBrainz user token (optional): lets "try these" look up songs by name. Sent only to the one endpoint that needs it. |

`config.env` is git-ignored. `config.example.env` documents every key.

## Settings (`settings.toml`)

What to build and how, separate from `config.env` (machine paths and secrets).
Each part of the tool has its own section; missing keys fall back to defaults.

| Section | Controls |
|---|---|
| `[build]` | `max_songs` per playlist (150; lists stop earlier where scores get weak), `skip_overlap` (skip a playlist that mostly repeats an earlier one), `use_windows` (use `[analysis]` windows; off by default), `skip_longer_than` (seconds; keeps hour-long mixes out of generated playlists; off by default) |
| `[analysis]` | `windows` (1 = CLAP/MAEST hear the middle 30 s, the default; 5 = also five windows across the song), `windows_min_length` / `windows_max_length` (seconds), e.g. only songs of 4.5 min or more |
| `[build.<family>]` | `enabled` and the family's own knobs, e.g. `[build.sound] groups = 15`, `[build.style] max = 12`, `[build.mood] moods = [...]`, `[build.era] enabled = false` |
| `[build.crowd]` | `themes` refreshed as `~ Crowd - <theme>` on every build (off by default) |
| `[crowd]` | public playlists per source, playlist size, `cache_days` for fetched web data |
| `[vibes]` | `"Name" = "description"`: one Vibe playlist each. Describe instruments, production and mood; CLAP was trained on audio captions. Or a seed vibe from artists or songs: `[vibes."Name"]` with `seeds = ["Gorillaz", "Tame Impala"]`, `min_rating = 8` (an artist brings its songs you rated that high) and an optional `text` to steer it. |

Edit it, then run `mine build` (or `mine update`).

## Output

Playlists go to `mined-playlists` in the music folder. Names start with a family:

| Prefix | |
|---|---|
| Sound | the whole library grouped by how it sounds |
| Style | Discogs styles heard in the audio (Synthwave, City Pop, Shoegaze, ...) |
| Mood | happy, sad, relaxed, aggressive, party, acoustic, instrumental, danceable |
| Vibe | your descriptions in `settings.toml` |
| Tempo | workout, wind down, focus |
| Era | decades (off by default) |
| You | on repeat, hidden gems, forgotten favourites (needs ListenBrainz) |
| Radio | songs like your most played ones, or any song via `radio` |
| Find / Crowd | from `find` / `crowd` (or `[build.crowd]` themes) |

**Automatic playlists start with `~ `** and are refilled on every
`update`/`build`. To keep one, remove the `~ ` from its name (or copy it): it is
never refilled again, though moved or converted songs in it are still followed.
Crowd, Find and `radio` playlists are never refilled.

Reports and the "try these" list go to `data/` (git-ignored), each as text and
as a self-contained HTML page (filter box, sortable columns, links; works
offline). `data/dashboard.html` links them all; `mine dashboard --remap` lays
its sound map out afresh (otherwise new songs are added to the existing layout).

## How it works

1. **scan**: [mutagen](https://mutagen.readthedocs.io/) reads tags (artist,
   title, MusicBrainz IDs, ISRC, a `RATING` tag) into SQLite, skipping paths in
   the ignore file. Moved, renamed, re-tagged or flac→mp3-converted files are
   recognised (file name, MBID, ISRC, artist + title, each with length within
   2 s) and keep their analysis.
2. **enrich**: ListenBrainz play counts (optional) and MusicBrainz community genre
   tags.
3. **analyze** (once per song; one read of the middle 2 minutes feeds all models):
   - [Essentia](https://essentia.upf.edu/) DSP (CPU) gives tempo, key and loudness.
   - **Discogs-EffNet** (ONNX, CPU) turns 3-second mel-spectrogram patches into a
     1280-d sound embedding plus 400 style scores; small heads on that embedding
     give moods, danceability, voice/instrumental and mood/theme tags.
   - From the central 30 s of the same audio (GPU when available): **CLAP**
     (`laion/larger_clap_general`), which embeds audio and text in one space so
     a description can be compared with songs, and **MAEST**, a Discogs-trained
     audio transformer, for 519 finer styles. Optionally (`[analysis] windows`)
     also from several 30 s windows across longer songs, whose middle isn't
     always typical.
4. **build**: similarity combines the EffNet and CLAP embeddings. k-means
   (seeded with the previous build, so groups stay stable) gives the Sound
   groups; MAEST + MusicBrainz tags give Style; the mood heads give Mood and
   Tempo; CLAP text prompts give Vibe. Each playlist is ordered by a greedy
   nearest-neighbour chain refined with 2-opt over sound, tempo (half/double
   aware), Camelot key and loudness.
5. **find / radio / crowd / recommend**: CLAP text search; nearest songs to a
   seed; theme playlists scored on public-playlist votes (each playlist weighted
   by how on-theme its content is, re-posted copies counted once), theme tags,
   MAEST styles, CLAP fit and ratings; and suggestions from ListenBrainz
   co-listening of songs you rated or play often (optionally only those that
   match a description or sound like an artist/song, with each suggestion's
   MusicBrainz tags checked against the theme).
6. **storage**: the average spectrum of three slices per FLAC reveals a lossy
   source (a sharp cut-off into silence where real recordings fade out);
   combined with ratings into convert/keep groups. Report only.

Details, formulas and measurements: [docs/how-it-works.md](docs/how-it-works.md).

## Privacy and network use

- The music folder is mounted **read-only**; only `mined-playlists` is written.
- The database, caches, reports and suggestions stay in `data/` on your machine.
- What leaves the machine: theme words to Deezer and ListenBrainz (`crowd`);
  MusicBrainz IDs / ISRCs of songs to ListenBrainz and MusicBrainz (tags,
  popularity, `recommend`); your ListenBrainz user name for play counts. Audio
  never leaves the machine.
- Requests are spaced to stay under each service's rate limit, honour
  ListenBrainz's rate-limit headers, and are saved for 7-14 days (offline runs
  use the saved copies). The
  ListenBrainz token is only sent where required, so a scrobbler using the same
  token is not affected. See "Network use and rate limits" in
  [docs/how-it-works.md](docs/how-it-works.md).

## Optional: foobar2000 panel

`foobar/mined-playlists-panel.js` is a [JScript Panel 3](https://www.foobar2000.org/components/view/foo_jscript_panel3)
script for foobar2000 2.x (64-bit) that lists the playlist folder in a panel.
Click a playlist to open it in foobar; playlists opened from the panel reload
when their file changes and close when a `~ ` file disappears. Other foobar
playlists are never touched.

Setup: enable layout editing (View > Layout), add a **JScript Panel 3** element,
right-click it > Configure, and replace the script with:

    // ==PREPROCESSOR==
    // @name "Mined playlists"
    // @import "%fb2k_component_path%helpers.txt"
    // @import "C:\path\to\playlist-miner\foobar\mined-playlists-panel.js"
    // ==/PREPROCESSOR==

Then set the panel property `MINED.FOLDER` to your `mined-playlists` folder.

## Troubleshooting

- **Docker Desktop on Windows: C: is filling up.** Docker keeps images and build
  cache in one virtual disk that does not shrink by itself. playlist-miner keeps
  its big files (models, GPU PyTorch) in your folders, but image builds leave
  cache: `docker builder prune` removes it, and compacting the disk returns the
  space (Docker Desktop's docs, "Reclaim disk space").
- **Running out of memory**: `mine update --workers 4` (or fewer).
- **"container name already in use"**: another run is still going; only one run
  at a time is allowed (two would lock the database).
- **A song analysed twice or not at all**: `mine stats` lists failed files;
  `mine analyze --retry-failed` retries them.
- **Slow on Windows**: Docker reads Windows drives slowly (~40 MB/s); the
  analysis seeks to the part of each file it needs, but the first run still
  takes about an hour per 4,500 songs.

## Uninstall

Delete this folder and the folders set as `MODELS`, `HF` and `GPU_TORCH`, then
`docker rmi playlist-miner`. Generated playlists are in `mined-playlists`.

## Credits and licences

The code is released under the [MIT licence](LICENSE).

The models are downloaded separately by `setup` / on first use and keep their
own licences:

- [Essentia](https://essentia.upf.edu/models.html) models (Discogs-EffNet and
  classifier heads), Music Technology Group, Universitat Pompeu Fabra:
  **CC BY-NC-SA 4.0** (non-commercial).
- [MAEST](https://huggingface.co/mtg-upf/discogs-maest-30s-pw-129e-519l)
  (MTG-UPF): no licence on its model card; MTG distributes the MAEST family
  through Essentia under CC BY-NC-SA 4.0, so treat it as **non-commercial**.
- [CLAP](https://huggingface.co/laion/larger_clap_general) (LAION): Apache-2.0.

Because of the non-commercial model licences, playlist-miner as a whole is for
personal, non-commercial use. Data comes from [ListenBrainz](https://listenbrainz.org/),
[MusicBrainz](https://musicbrainz.org/) and the [Deezer API](https://developers.deezer.com/api),
used within their public API terms and rate limits.
