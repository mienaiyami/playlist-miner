# How playlist-miner works

playlist-miner turns a folder of music files into playlists. It never edits the
music: the library is mounted read-only in Docker and the only thing it writes
there is `.m3u8` files in one output folder.

```
music files ──scan──▶ ┌──────────────┐ ──build──▶ automatic playlists
ListenBrainz ─enrich─▶ │              │ ──radio──▶ "songs like X"
audio ──────analyze──▶ │  library.db  │ ──find───▶ "songs matching a description"
audio ─────────deep──▶ └──────────────┘ ──crowd──▶ themed playlists
                                ▲                     ▲
                                └─ Deezer / ListenBrainz public playlists
```

## 1. scan: tags into the database

Walks the library and reads each audio file's tags with mutagen: artist, title,
album, date, genre, MusicBrainz recording/artist IDs and ISRC. A file is only
re-read when its size or modification time changed, so routine runs are quick.

Files excluded by Syncthing's `.stignore` in the library root are skipped, with
Syncthing's pattern rules (`//` comments, `/` anchoring, `*`, `**`, `?`, `!`
exceptions, `(?i)`; first match wins). Songs already in the database stay
when a pattern starts to cover them; only new files are kept out.

Songs are identified by path, but analysis results move with the song:

| Change | What happens |
|---|---|
| Tags edited (e.g. Picard) | tags re-read, analysis kept: the audio did not change |
| File moved or renamed | matched by file name + size; analysis copied |
| Moved and re-tagged at once | matched by any identity it still shares (file name, MusicBrainz recording ID, ISRC, artist + title) with a length within 2 s; analysis copied |
| Converted (flac → mp3) or another copy | matched the same way; analysis copied |
| File deleted | removed from the database |

When the same song exists in several formats, playlists use the best one
(flac > wv/ape > m4a > opus/ogg > mp3). Copies are recognised by MusicBrainz
ID or artist + title, and also when only the title matches but the length
agrees within 3 s and the audio embeddings are very similar (≥ 0.93), which
catches an artist written two ways (romaji and Japanese) or a "feat." variant.

When a move or conversion is detected, `scan` rewrites the moved paths in
every `.m3u8` in the output folder, including playlists you kept (see Files
below), so they keep playing. Playlists the tool still owns also lose entries
whose file was deleted; kept ones are otherwise left exactly as they are.
Playlists outside the output folder are never touched.

## 2. enrich: data from ListenBrainz

- **Play counts**: all of the configured user's listens, matched to files by
  MusicBrainz ID, then ISRC, then artist + title. Used by the *You* and
  *Radio* playlists. Fetched fresh each run.
- **Genre tags**: MusicBrainz community tags for each recording, its release
  group and its artist (`/1/metadata/recording`, 50 songs per request).
  Fetched once per song. Artist tags are shared with that artist's songs that
  have no MusicBrainz ID.

## 3. analyze: listening to the audio

Each song is analysed once (about 2 songs/s, using all CPU cores but two). The middle
2 minutes are decoded with Essentia and fed to:

| Output | How |
|---|---|
| tempo (BPM), key and scale | Essentia DSP (`RhythmExtractor2013`, `KeyExtractor`) |
| loudness | RMS level of the segment |
| sound embedding (1280 numbers) | Discogs-EffNet, a network trained on Discogs music; songs that sound alike get nearby embeddings |
| 400 Discogs style scores | same network (e.g. *Electronic---Synthwave*) |
| moods: happy, sad, relaxed, aggressive, party, acoustic, electronic | small classifiers on the embedding |
| danceable, instrumental/voice, approachability, engagement | small classifiers/regressors on the embedding |
| 56 mood/theme scores (dreamy, dark, epic, ...) | MTG-Jamendo classifier on the embedding |

The network runs on 3-second patches; results are averaged over the segment.
Models are the ONNX versions from essentia.upf.edu/models (about 26 MB, CC
BY-NC-SA 4.0), run with onnxruntime. No TensorFlow, no GPU.

Analysis can be stopped at any time; finished songs are saved every 25.
Files that cannot be decoded are recorded as failed and skipped next time
(`analyze --retry-failed` tries them again).

## 4. deep: larger models

A second pass, also once per song, with two Hugging Face models on PyTorch.
Both look at the middle 30 s. On the CPU, 7 processes x 2 threads each decode
and run the models. With `mine gpu ...`, CPU workers decode audio and prepare
model inputs while one process runs both models on the GPU (models ~8x faster;
overall speed is then limited by reading files, see below).

| Model | Output |
|---|---|
| CLAP, `laion/larger_clap_general` | a 512-number embedding shared by audio and text: "sad piano ballad" lands near sad piano songs |
| MAEST, `mtg-upf/discogs-maest-30s-pw-129e-519l` | 519 Discogs style scores; a transformer that is more accurate than EffNet's 400 |

`laion/larger_clap_music` would seem the obvious CLAP, but its text branch is
broken on the Hub (every sentence gets the same embedding), so the general
model is used; it was also trained on music and works well on it.

MAEST's input (96-band log mel spectrogram, 16 kHz) is computed in
`pm/deep.py` with transformers' audio utilities, matching the model's
preprocessing settings, so the repo's custom Python code is never run.
Models are cached in the HF folder from `config.cmd` (about 1.1 GB).

### Reading audio

Docker Desktop reads Windows drives slowly (about 37 MB/s measured), and a
decoder that starts at the beginning of a file reads most of it to reach the
middle. `pm/audio.py` uses soundfile (libsndfile) to seek straight to the
needed slice for FLAC, WAV, Ogg/Opus and MP3 (about 4x more songs/s);
other formats fall back to Essentia's decoder. Both passes use it.

Audio is analysed at its own level, as the models were trained: no gain and no
clipping. (Analysis version 1 went through Essentia's EasyLoader with
`replayGain=0`, which means +6 dB with peaks clipped at ±1; version 2 fixed
that and re-analysed the library.)

### GPU mode

When `GPU_TORCH` is set in `config.cmd`, every command runs the same image with
`--gpus all` and puts a CUDA build of PyTorch (cu128: Blackwell and older NVIDIA
cards) in front of the image's CPU one (`mine cpu <command>` skips it; loading it
from the host folder adds ~10 s to startup). It is installed once into the `GPU_TORCH` folder from
`config.cmd` (about 4.5 GB; pip's temporary files go there too, so Docker's
own disk does not grow) and reused. Only the NVIDIA driver is needed on the
host. Unused CUDA parts are removed (triton, cuSOLVER, NVRTC, cuDNN's
engines); cuDNN is switched off, and torch's own kernels give identical
results (checked: CLAP cosine 1.0000, MAEST within 0.0002). Uses ~1.2 GB VRAM.

## 5. build: automatic playlists

All generators work on the analysed songs (one copy per song).

**Similarity** everywhere (clusters, radio, flow order, hidden gems, crowd
expansion) uses the EffNet and CLAP embeddings together, weighted equally:
EffNet captures timbre and production, CLAP broader character. **Style scores**
come from MAEST once every song has been through `deep`, otherwise from EffNet.

| Prefix | Method |
|---|---|
| **Sound** | k-means on the embeddings, about one cluster per 110 songs; clusters under 8 songs join their nearest neighbour. Every song is in exactly one, so the whole library is covered. Named after the cluster's top two styles, plus a mood when the cluster stands out for it. Clusters are stable: each build starts from the previous build's centroids (stored in the database), new songs join the nearest group, a group keeps its name while its centre stays close (cosine ≥ 0.9), and new groups appear only as the library grows. |
| **Style** | songs whose top-3 Discogs styles include the style with score ≥ 0.15, plus songs whose MusicBrainz tags name the style. Styles sharing a name under different parents are merged. K-pop is over-predicted by the model, so it needs tag support. Kept when ≥ 15 songs; the 35 largest. |
| **Mood** | songs above both 0.6 and the library's 88th percentile for that mood |
| **Vibe** | one per line of `vibes.txt` (`Name | description`): songs whose CLAP match to the description is at least 1.8 standard deviations above the library average, up to 80, at most 4 per artist. Before `deep` has run, MTG-Jamendo theme labels are used instead. |
| **Tempo** | Workout: highest combined danceability, party, aggression, engagement and loudness, at 115–180 BPM. Wind Down: relaxed + acoustic, low energy. Focus: instrumental, calm. |
| **Era** | decade from the date tag |
| **You** | On Repeat: played 3+ times. Hidden Gems: never-played songs closest to the play-weighted average embedding of what you play. Forgotten Favourites: played 4+ times, not in the last 45 days. |
| **Radio** | for the most played songs: the 50 closest songs by 0.75 × embedding similarity + 0.25 × style-profile similarity, at most 3 per artist |

Most generators cap songs per artist so one artist cannot fill a playlist.

### Ordering for flow

Every playlist is ordered as a chain. It starts with the most typical song (or
the seed, for radio), then repeatedly picks the nearest remaining song, where
distance is

    (1 − embedding similarity) + 0.12 × tempo difference + 0.06 × key distance

Tempo difference allows half and double time. Key distance uses the Camelot
wheel, so harmonically compatible keys are close. Among the 6 nearest songs, one
by a different artist is preferred.

### Files

Playlists `build` refills each run are named with a `~ ` prefix
(`~ Sound - Synthwave.m3u8`). To keep one as it is, rename it without the
prefix or copy it to another name: `build` only replaces and deletes prefixed
files it wrote itself (listed in `data/generated.json`). Crowd, find and radio
playlists have no prefix; they are written once and never refilled.

Playlists are UTF-8 `.m3u8` files listing only paths (no `#EXTINF`; players read titles from the files), relative to the output folder (e.g.
`..\Artist\Song.flac`), so they work wherever the library is synced. `build`
remembers what it wrote (`data/generated.json`) and deletes only its own
outdated files.

## find: playlists from a description

`find "sad piano for late night" "warm bossa nova"` scores every song by CLAP
similarity to each text and takes the best 60 (`--size`; at most 3 per artist),
ordered for flow, one playlist per description.
Descriptions of sound work best (instruments, mood, genre, tempo); facts CLAP
cannot hear, like a song's year or language, work poorly.

## crowd: playlists from other people

1. Search Deezer (`/search/playlist`) and ListenBrainz (`/1/playlist/search`)
   for public playlists on the theme. ListenBrainz search is fuzzy, so only
   titles containing every word of the theme are kept.
2. Match their tracks to the library: MusicBrainz ID, then ISRC, then
   normalised artist + title (feat./remaster/version suffixes ignored).
3. Each playlist votes once for each song in it, with a bonus of up to 0.25
   for songs near its top. Once 25+ songs have 2 or more votes, songs with a
   single vote are dropped.
4. Expand: songs whose embedding is as close to the vote-weighted centre as a
   typical pick, and whose CLAP match to the theme text is above average
   (z ≥ 0.5), are added (up to half as many), so songs no public playlist
   lists can join.
5. A report lists the public playlists that overlap most with the library and
   songs that kept appearing but are not in it.

HTTP responses are cached for 7 days (`data/http`), so repeating a theme within
a week gives the same result.

## Storage

| Path | Contents |
|---|---|
| `data/library.db` | SQLite: `tracks`, `features` (analysis, embeddings as float16), `tags`, `listens`, `kv` |
| `data/http/` | cached API responses |
| `data/reports/` | build and crowd reports |
| `data/generated.json` | which playlist files this tool wrote |

Only one run at a time: `mine.cmd` names its container, so Docker refuses a
second one. SQLite locking does not work across containers on a Windows
mount, and two runs at once can hang.
