# How playlist-miner works

playlist-miner turns a folder of music files into playlists. It never edits the
music: the library is mounted read-only in Docker and the only thing it writes
there is `.m3u8` files in one output folder.

```
music files ──scan──▶ ┌──────────────┐ ──build──▶ automatic playlists
ListenBrainz ─enrich─▶ │              │ ──radio──▶ "songs like X"
audio ──────analyze──▶ │  library.db  │ ──find───▶ "songs matching a description"
                       └──────────────┘ ──crowd──▶ themed playlists
                                ▲                     ▲
                                └─ Deezer / ListenBrainz public playlists
```

## 1. scan: tags into the database

Walks the library and reads each audio file's tags with mutagen: artist, title,
album, date, genre, MusicBrainz recording/artist IDs, ISRC, Picard's ARTISTS
(each credited artist separately) and the user's
RATING (FLAC `RATING`, MP3 `TXXX:rating`, 1-10; missing = not rated yet). A file is only
re-read when its size or modification time changed, so routine runs are quick.

Paths listed in the ignore file in the library root are skipped: `.minerignore`
by default, or any name set as `IGNORE_FILE` in `config.env` (e.g. `.stignore` to
reuse Syncthing's). The syntax is Syncthing's, close to `.gitignore`: `//`
comments, `/` anchoring, `*`, `**`, `?`, `[...]`, `!` exceptions, `(?i)`; a
folder pattern covers its contents; the first matching line wins. Songs already
in the database stay when a pattern starts to cover them; only new files are
kept out.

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

**Lead artist.** Per-artist caps, the flow ordering and artist counts use each
song's lead artist, so "Gorillaz", "Gorillaz ft Popcaan" and "Gorillaz; De La
Soul" are one artist. With Picard's ARTISTS tag (85 % of one real library) the
lead is its first name, which is exact: "Post Malone & Swae Lee" is Post
Malone, "Daryl Hall & John Oates" stays one artist. Without it, the credit
text is split: `;`, feat./ft./featuring, `w/`, `×`, `vs.`, `meets` and ` / `
always end the lead artist; `&`, `,`, `+`, `and`, `x` and `with` end it only
when the part before or right after is credited alone somewhere in the library
(so "Kendrick Lamar & SZA" is Kendrick Lamar, while "Tyler, The Creator",
"Florence + the Machine" and "RY X" stay whole). "(produced by ...)" is dropped
and "SawanoHiroyuki[nZk]:ReN" is led by SawanoHiroyuki[nZk]. On that library:
1,130 distinct credit strings, 675 lead artists. Matching songs across sources
(ListenBrainz, crowd, suggestions) keeps the simpler first-name key, whose
values are stored.

## 2. enrich: data from ListenBrainz

- **Play counts**: all of the configured user's listens, matched to files by
  MusicBrainz ID, then ISRC, then artist + title. Used by the *You* and
  *Radio* playlists. Fetched fresh each run.
- **Genre tags**: MusicBrainz community tags for each recording, its release
  group and its artist (`/1/metadata/recording`, 50 songs per request).
  Fetched once per song. Artist tags are shared with that artist's songs that
  have no MusicBrainz ID.

## 3. analyze: listening to the audio

Each song is analysed once, in one pass (`pm/pipeline.py`): worker processes
read the middle 2 minutes of the file once, at its own sample rate, and

- run the DSP and EffNet models below on it (resampled to 44.1 kHz), and
- cut the central 30 s from the same audio and prepare the inputs for CLAP
  and MAEST (section 4), which one process runs, on the GPU when available.

Songs only do the parts they still need (each part has its own version number,
so a model change re-runs only its part). Before the merge these were two
passes that each read the file; the single read measured 1.57x faster on 120
songs (121 s -> 77 s) and 22 % faster on 10 songs, with identical results.

First part, on the CPU:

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

## 4. The larger models (part of analyze)

Two Hugging Face models on PyTorch, on the central 30 s of the audio read in
step 3. Workers prepare their inputs on the CPU; one process runs both models,
on the GPU when available (models ~8x faster than on the CPU) or else on the
CPU with half the cores. Overall speed is limited by reading files (see below).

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
Models are cached in the HF folder from `config.env` (about 1.1 GB).

### Optional: windows across the song

The middle 30 s is usually typical of a song, but not always: an intro, a
breakdown or a beat switch can sit there. Measured on 300 songs by hearing five
30 s windows (at 10, 30, 50, 70 and 90 % of each song) and asking whether the
middle is further from the rest of its own song than the song's tenth most
similar other song is: 4 % of songs up to 6 minutes, 18 % of longer ones. In
the same sample, 47 song-and-vibe decisions said yes on the middle where most
of the song said no, and 20 the other way round.

With `[analysis] windows = 5` (off by default), `analyze` also runs CLAP and
MAEST on those five windows, for songs between `windows_min_length` and
`windows_max_length` seconds, and stores them next to the middle-only results,
which stay. With `[build] use_windows = true`, a song that has windows:

- sounds like the average of its windows (CLAP half of the similarity space)
  and has the average of their MAEST styles;
- matches a description (vibes, `find`, seed-vibe text) with the score that at
  least 60 % of its windows reach (3 of 5), so it has to fit most of the way
  through;
- shows "steady / changes some / changes a lot" and its style per window in
  the dashboard (1 − mean similarity between windows: under 0.15, under 0.25,
  above).

Songs without windows keep the middle-only results. Cost: five 30 s reads and
five CLAP/MAEST runs per song, once.

`[build] skip_longer_than` (seconds, off by default) keeps very long files out
of generated playlists, `radio`, `find` and `crowd`: in one library, 52 of the
53 files over 20 minutes were whole mixes or playlists uploaded as one file.
They stay in the dashboard.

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

When `GPU_TORCH` is set in `config.env`, every command runs the same image with
`--gpus all` and puts a CUDA build of PyTorch (cu128: Blackwell and older NVIDIA
cards) in front of the image's CPU one (`mine cpu <command>` skips it; loading it
from the host folder adds ~10 s to startup). It is installed once into the `GPU_TORCH` folder from
`config.env` (about 4.5 GB; pip's temporary files go there too, so Docker's
own disk does not grow) and reused. Only the NVIDIA driver is needed on the
host. Unused CUDA parts are removed (triton, cuSOLVER, NVRTC, cuDNN's
engines); cuDNN is switched off, and torch's own kernels give identical
results (checked: CLAP cosine 1.0000, MAEST within 0.0002). Uses ~1.2 GB VRAM.

## 5. build: automatic playlists

Which families are built, and their sizes and thresholds, come from
`settings.toml` (`[build]` and one `[build.<family>]` section each; missing keys
fall back to built-in defaults). All generators work on the analysed songs (one
copy per song). Every family ranks songs by its own score, keeps only songs
above its quality bar, and stops at `max_songs` (default 150): lists are not
padded to a size. Families are built in the order vibe, crowd, sound, style,
mood, tempo, era, you, radio; a playlist whose songs are mostly
(`skip_overlap`, default 75 % of the smaller list) already in an earlier one is
skipped, except vibes, which are your own. `mine build <family>` builds a
family once even if it is off: files without the `~ ` prefix, never refilled.

**Similarity** everywhere (clusters, radio, flow order, hidden gems, crowd
expansion) uses the EffNet and CLAP embeddings together, weighted equally:
EffNet captures timbre and production, CLAP broader character. **Style scores**
come from MAEST once every song has MAEST scores, otherwise from EffNet.

| Prefix | Method |
|---|---|
| Prefix | Method (default settings) |
|---|---|
| **Vibe** | one per entry in `[vibes]` (`"Name" = "description"`): songs whose CLAP match to the description is at least `threshold` (1.8) standard deviations above the library average, at most 4 per artist, needing `min_songs` (15). CLAP was trained on audio captions, so descriptions of instruments, production and mood work best. Until songs have CLAP embeddings, MTG-Jamendo theme labels are used instead. **Seed vibes** (`[vibes."Name"]` with `seeds`): the seed songs (an artist brings its songs rated `min_rating`, 8, or higher) plus the songs that fit them as a group, at least `threshold` (1.5) standard deviations above average, at most `per_artist` (3) per artist; songs rated 1-4 are left out. The fit blends four z-scored signals: sound (mean similarity to the three closest seeds) 0.4, the seeds' average style profile 0.2, shared MusicBrainz tags 0.15 and CLAP match to the optional `text` 0.25 (without text: 0.5/0.3/0.2). Sound alone placed a Gorillaz + Tame Impala set next to polished pop (18 of 116 songs were Coldplay, Katy Perry, Britney Spears and the like); the blend cut that to 5 of 90 and brought in Arctic Monkeys, MGMT, Mild High Club and Radiohead. |
| **Crowd** | (off by default) each theme in `[build.crowd] themes`, as in `crowd` below, refreshed every build; fetched web data is reused for `[crowd] cache_days`. |
| **Sound** | k-means on the embeddings into `groups` (15) clusters; clusters under 8 songs join their nearest neighbour. Each playlist keeps the songs most typical of its group: songs more than 1 standard deviation below the group's mean similarity to its centre are left out. Named after the cluster's top two styles, plus a mood when the cluster stands out for it. Groups are stable: a build starts from the previous build's centroids when their number matches, and a group keeps its name while its centre stays close (cosine ≥ 0.9). |
| **Style** | songs whose top-3 Discogs styles include the style with score ≥ 0.15, plus songs whose MusicBrainz tags name the style; styles sharing a name under different parents are merged. Umbrella styles covering more than `max_share` (8 %) of the library are left out (the Sound groups cover those), as are labels in `skip` (Vocal, Ballad, Instrumental, Theme, Experimental) and styles sharing `max_overlap` (60 %) of their songs with a bigger one. Up to `max` (12) styles with `min_songs` (40). K-pop is over-predicted by the model, so it needs tag support. |
| **Mood** | the `moods` listed (happy, sad, relaxed, energetic): songs above both 0.6 and the library's 88th percentile for that mood; energetic = combined danceability, party, aggression, engagement and loudness at least 1 standard deviation above average. |
| **Tempo** | Workout: energy ≥ 1 standard deviation at 115–180 BPM (half/double aware). Wind Down: relaxed + acoustic, low energy, ≥ 1 SD. Focus: instrumental and calm, ≥ 1 SD. |
| **Era** | (off by default) one per decade from the date tag, the songs most typical of the decade's sound first. |
| **You** | On Repeat: played 3+ times. Hidden Gems: never-played songs whose sound is at least 1 SD closer than average to the play-weighted average of what you play. Forgotten Favourites: played 4+ times, not in the last 45 days. |
| **Radio** | for the `count` (5) most played songs: the `size` (50) closest songs by 0.75 × embedding similarity + 0.25 × style-profile similarity, at most 3 per artist |

Most generators cap songs per artist so one artist cannot fill a playlist.

### Ordering for flow

Every playlist is ordered by transition cost between consecutive songs:

    (1 − embedding similarity) + 0.12 × tempo + 0.06 × key + 0.05 × loudness − pair bonus

Tempo difference allows half and double time; key distance uses the Camelot
wheel; loudness counts jumps up to 6 dB; the pair bonus (crowd) rewards songs
that sit next to each other in public playlists.

Two songs by the same artist next to each other add 0.35.

1. Greedy chain from the most typical song (or the seed, for radio): each next
   song is the cheapest remaining one.
2. 2-opt: stretches of the chain are reversed while that lowers the total of
   cost^1.5, so one big jump counts more than several small ones (removes the
   rough leftovers greedy chains end with). Time-boxed to 3 s per playlist.

Measured on 7 playlists against greedy alone: lower mean, 95th-percentile and
worst transition in every one (worst e.g. 0.84 → 0.61), and no same-artist
neighbours. (An earlier version split same-artist neighbours by swapping after
2-opt; the swaps undid the smoothing.) The penalty still left a few pairs
(8 in 52 playlists once lead artists were exact), so a last step moves the
second song of a pair to the cheapest place where neither neighbour shares its
artist; it touches only those songs. Afterwards: none in all 52.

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

`crowd "anime"` combines public playlists with the library's own evidence.
Progress is printed at each step.

1. **Fetch** up to 25 public playlists each from Deezer (`/search/playlist`,
   up to 400 tracks each) and ListenBrainz (`/1/playlist/search`). Titles are
   not trusted either way: search results with odd names are kept and judged
   by content (step 3). Re-posted copies (70 %+ of tracks shared with a playlist
   already kept, Jaccard) are dropped, so one playlist posted three times
   votes once.
2. **Match** their tracks to the library: MusicBrainz ID, then ISRC, then
   normalised artist + title (feat./remaster/version suffixes ignored). Every
   copy of a song (flac/mp3 twins, two artist spellings) maps to one song.
3. **Weigh each public playlist by its content**:
   `0.2 + 0.5 × consensus + 0.3 × relevance`, clipped to 0.1-1, where
   consensus = share of its tracks that also appear in another of the
   playlists (saturating at 30 %), and relevance = how well its matched songs
   fit the theme (mean CLAP fit and share carrying a theme tag; 0.5 when fewer
   than 3 matched). Off-topic playlists that only share a search keyword end up
   around 0.35; well-agreed ones near 0.9.
4. **Score every song in the library** on several signals:

       1.6 × votes + 1.0 × tags + 0.8 × fit + rating

   - votes: `1 − exp(−v / 1.5)`, where v sums the weights of the playlists the
     song is in, with a bonus of up to 0.25 near a playlist's top;
   - tags: 1 when a MusicBrainz tag (song, release or artist) names the theme,
     0.6 when one of the song's top-5 MAEST styles does (e.g. "City Pop");
   - fit: the song's CLAP match to the theme text, as a z-score over the
     library, clipped to 0-3 and scaled to 0-1;
   - rating: the RATING tag (1-10) as `(rating − 6) / 4 × 0.25` (+0.25 at 10,
     −0.125 at 4). Unrated songs get 0: missing means not rated yet.
5. **Select**: songs vouched for by votes or tags; songs that are sound
   outliers (more than 2 standard deviations below the selection's mean
   similarity to its centre) are dropped. With expansion (default), songs no
   playlist or tag names can join when CLAP fit ≥ 2 and they sound at least as
   close to the centre as a typical pick. Then best score first, at most 4 per
   artist, up to `--size` (default 80), and only scores ≥ 0.75, so a thin theme
   gives a shorter playlist rather than filler.
6. **Order** for flow (below), with a bonus for pairs that sit next to each
   other in public playlists.
7. **Report** (`data/reports/crowd - <theme>.txt`): each song with its score
   and reasons, every public playlist with its weight, and songs the playlists
   share that are not in the library. Those also go to the "try these" list.

Fetched web data is saved in `data/http` and reused for `[crowd] cache_days`
(7), so repeating a theme within that time makes no requests and gives the same
result; messages say whether data came from saved copies or the network.
Offline behaviour:

- when a site cannot be reached, saved copies of any age are used instead and
  the site is not tried again during the run (one retry, 20 s timeout), so a
  run without internet finishes in seconds rather than hanging;
- `--offline` uses saved copies only; `--refresh` fetches again even when the
  saved copy is recent (still falling back to it if the fetch fails);
- the CLAP and MAEST models load from the local Hugging Face cache first and
  only go online if they were never downloaded. (Hugging Face otherwise checks
  online on every load, retrying for minutes without internet. CLAP is loaded
  from its main revision without forcing safetensors: that repo's main revision
  has only `pytorch_model.bin`, and forcing safetensors fetches them from a
  conversion revision that cannot be loaded offline.)

Tested with the container's network disabled: a crowd run finished in 16 s
from saved copies.

### Network use and rate limits

Requests are spaced per host (Deezer 0.15 s, ListenBrainz 0.5 s, MusicBrainz
1.1 s), staying under each service's limit (ListenBrainz: 30 per 10 s; Deezer:
50 per 5 s; MusicBrainz: ~1 per s). When ListenBrainz reports 5 or fewer
requests left in its window, the next request waits for the reset; on HTTP 429
the server's `Retry-After` is honoured. Rough counts for a first run (repeats
are mostly cached): `crowd` up to ~100 Deezer, ~30 ListenBrainz and up to 40
MusicBrainz requests; `recommend` ~160 ListenBrainz (mostly the labs host) and
up to 40 MusicBrainz; `update` ~2; `find`/`build`/`radio` none.

The ListenBrainz token is sent **only** to the name lookup that requires it.
ListenBrainz counts token requests against the user's own allowance, which a
scrobbler using the same token shares; anonymous requests count against the IP
address, so the tool cannot crowd out scrobbles.

## recommend: "try these"

`data/recommendations.json` keeps one entry per song you don't own, merged
across runs (by ISRC, MBID or artist + title), with artist, title, MBID, ISRC,
links and the evidence for it. `data/recommendations.md` is the readable top
300 (at most 2 per artist) with MusicBrainz, ListenBrainz, YouTube and Deezer
links. Songs that appear in the library are dropped automatically.

Sources (only signals of liking: owning a song, or playing it once, is not
taken as liking it):
- **crowd**: songs shared by the public playlists of a theme you ran (weight =
  sum of those playlists' weights; only songs in 2+ playlists).
- **similar** (`recommend`): ListenBrainz "similar recordings", songs played in
  the same listening sessions, for up to 150 seed songs you like: rated 6+
  (`--min-rating`) or played 3+ times (`--min-plays`), at most 2 per artist,
  best-liked first. Each seed's evidence is weighted by how much you like it:
  rating 6 → 0.2 … 10 → 1.0, or plays 3 → ~0.4, 8 → 0.75, 16+ → 1.0 (the
  stronger of the two).

Score: `Σ source weight × log(1 + evidence)` (similar 1.2, crowd 1.0), minus a
small penalty past ~10k ListenBrainz listeners so evergreen hits played
alongside everything don't crowd out closer matches.
MBIDs are filled by ListenBrainz's bulk name lookup (needs `LB_TOKEN` in
config.env) or MusicBrainz's ISRC lookup; listener counts come from
ListenBrainz popularity (top 40-80 entries per run).

### Focused suggestions

`recommend "dreamy shoegaze"` (or an artist / song in the library) works on one
theme and writes its own report (`data/reports/recommendations - <theme>.html`),
leaving the overall list unchanged:

1. **Seeds**: liked songs (rated 6+ or played 3+ times) ranked by how well they
   fit the theme: CLAP match to the description (z-score over the library), or
   for an artist/song, similarity of sound to it. Only songs with z >= 1 qualify;
   up to 40, at most 3 per artist; each seed's evidence is weighted by its fit.
2. **Suggestions**: ListenBrainz similar-recordings of those seeds, scored as in
   the overall list.
3. **Theme check**: MusicBrainz tags of the top 300 suggestions (recording,
   release group, artist; batched, cached) are compared with the theme. The
   main signal is tag overlap: the share of a suggestion's top 8 tags that are
   theme tags (for an artist/song, its own top 12 tags, compared loosely so
   "synth-pop" = "synth pop"; for a description, tags sharing a 5-letter word
   stem with it, so "dreamy" ~ "dream pop"). CLAP text similarity of the tag
   lists adds a weaker second opinion (it tells comma-separated genre lists
   apart poorly). Fit = z(overlap) + 0.5 z(CLAP); final rank = score + 0.8 x
   fit (clipped to +-2); songs without tags stay neutral. In a test around a
   darkwave artist, chart-pop suggestions that came in through one seed dropped
   from rank 6-23 to 31-147.

## storage: FLAC to MP3 candidates

`storage` reports which FLACs could be converted to MP3 to save space; it never
changes files (convert with your own tool; `scan` then follows the new file).

For each FLAC, three 20 s slices (at 25, 50 and 75 % of the song) are read and
their average power spectrum is computed (8192-point FFT, Hann window, smoothed
over ~100 Hz with edge padding). The **cut-off** is the highest frequency whose
level is within 60 dB of the music's typical 2-8 kHz level; the **cliff** is how
far the spectrum drops from just below the cut-off into near-silence just above
it (0 when there is no near-silence above).
Lossy encoders remove everything above a fixed frequency, leaving a sharp
shelf; genuine recordings fade out gradually.

| Verdict | Rule |
|---|---|
| lossy | cliff ≥ 25 dB and cut-off ≤ 19.5 kHz (e.g. 128-192 kb/s or V0 sources) |
| maybe-lossy | cliff ≥ 25 dB and cut-off ≤ 20.8 kHz (typical of 320 kb/s sources) |
| upsampled | hi-res file (> 48 kHz) with a shelf below 23 kHz: CD content |
| genuine | anything else, including sharp edges at 21 kHz+ (mastering filters) |

Calibrated on 40 known MP3s and 40 FLACs from a real library: every 320 kb/s
CBR MP3 was caught (cut-off 20.1-20.3 kHz, cliff 39-69 dB), as were lower
bitrates; no FLAC was flagged. Modern VBR MP3s that keep content up to the top
of the band (no low-pass) cannot be detected by any spectrum method, so a FLAC
made from one reads as genuine: the check has high precision and partial
recall, which is the safe direction for a label that invites conversion.

Groups, each with the space it would save at V0 (~245 kb/s): **safe** (lossy or
upsampled: nothing to lose), **probably fine** (genuine, rated 1-5), **your
call** (unrated, rated 6-7, or maybe-lossy), **keep** (rated 8-10). Results are
stored per file and only new or changed FLACs are measured again.

Whether you can hear V0/320 at all is personal: an ABX test (e.g. foobar2000's
ABX Comparator, foo_abx) on a few tracks tells you how much the rest matters.

## dashboard: the library on one page

`dashboard` writes `data/dashboard.html`, and every full `build` refreshes it.
The page is the template `pm/dashboard.html` with the data embedded as JSON
(about 1.2 MB for 4,500 songs). It needs no server, makes no requests and
draws its charts with plain SVG and canvas. Tabs:

- **Overview**: totals, tag and analysis coverage, recently changed files and
  the largest styles.
- **Explore**: the sound map and a searchable, sortable song table that share
  one filter (text, style, mood). Clicking a song shows its details and the ten
  songs closest to it in the similarity space (the same EffNet + CLAP space
  `radio` uses). The map can be coloured by energy, happy/sad, tempo, year,
  rating or plays, each as a single-hue scale. Songs without a value are grey.
- **Playlists**: every playlist in the output folder, read back from its
  file, with what it was built from (a vibe's description or seeds, or its
  family) and its make-up: median tempo and the middle 80 %, energy, happy
  share, minor keys, release years, how many you rated or played, each next
  to the library's own figure; its styles, moods and artists; a tempo
  histogram; and its songs in playlist order. "Show on the map" filters
  Explore to the playlist.
- **Stats**: styles as a two-level tree, a mood map (happy/sad across,
  calm/energetic up), tempo histogram, Camelot key wheel, release years,
  ratings and plays, storage by format and the FLAC check, playlists per
  family. Each chart has hover details and a table view.
- **Reports**: links to every report and doc, the playlist folder, all
  playlists and the top "try these" suggestions.

**The sound map** is a t-SNE of the similarity space: PCA to 50 dimensions,
perplexity 30, 750 iterations (exact algorithm in torch, on the GPU when
there is one; a first `mine dashboard` took 36 s for 4,500 songs, container
start included). t-SNE keeps neighbourhoods and not
distances, so nearby dots sound alike but the gap between two clusters means
little. Positions are stored in the database (`map_xy`) so the layout stays
put. A new song is placed at the average position of its five nearest mapped
songs. The map is recomputed only when over 10 % of songs are unmapped, or
with `--remap`.

The "similar" list and the map can disagree a little. The list ranks the full
similarity space, while the map is a 2-D compromise, so a close song can be
drawn a little apart.

## Storage

| Path | Contents |
|---|---|
| `data/library.db` | SQLite: `tracks`, `features` (analysis, embeddings as float16), `tags`, `listens`, `kv`, `map_xy` (sound map), `spectrum` (storage check) |
| `data/dashboard.html` | the dashboard page |
| `data/http/` | cached API responses |
| `data/reports/` | build and crowd reports |
| `data/generated.json` | which playlist files this tool wrote |

Only one run at a time: the launcher names its container, so Docker refuses a
second one. SQLite locking does not work across containers on a Windows
mount, and two runs at once can hang.
