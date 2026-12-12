# playlist-miner

Makes playlists from your own music library. It keeps a local database of every
song (tags, audio analysis, ListenBrainz plays, MusicBrainz genre tags) and
builds playlists from it: by sound, style, mood, tempo, era, your listening, and
from public playlists other people made. Runs entirely in Docker and never
modifies your music files.

How it works, in detail: [docs/how-it-works.md](docs/how-it-works.md).

## Setup

1. Copy `config.example.cmd` to `config.cmd` and set the music folder, a models
   folder and (optionally) your ListenBrainz user name.
2. Download the models (about 26 MB) into the models folder. In Git Bash:

       cd /path/to/models/essentia
       for rel in $(cat /path/to/playlist-miner/models.txt); do for ext in onnx json; do
         curl -sfLO "https://essentia.upf.edu/models/$rel.$ext"; done; done

3. Build the image (~430 MB): `docker build -t playlist-miner .`
4. `mine.cmd update`. The first run analyses every song (about 2 songs/s).
   Later runs only analyse new songs.

## Commands

    mine.cmd update                       scan + enrich + analyze + build: the usual command
    mine.cmd radio "song title"           songs that sound like one song
    mine.cmd crowd "rainy day" "city pop" playlists from public playlists on a theme
    mine.cmd stats                        what the database knows

The steps of `update` also run alone: `scan`, `enrich`, `analyze`
(`--retry-failed`, `--workers N`), `build` (`--dry-run`).

## Output

Playlists go to `mined-playlists` in the music folder, with relative paths so
they keep working on a synced phone. Names start with a family:

| Prefix | |
|---|---|
| Sound | the whole library grouped by how it sounds |
| Style | Discogs styles heard in the audio (Synthwave, City Pop, Shoegaze, ...) |
| Mood | happy, sad, relaxed, aggressive, party, acoustic, instrumental, danceable |
| Vibe | dreamy, dark, epic, uplifting, ... |
| Tempo | workout, wind down, focus |
| Era | decades |
| You | on repeat, hidden gems, forgotten favourites (needs ListenBrainz) |
| Radio | songs like your most played ones, or any song via `radio` |
| Crowd | from `crowd` |

Playlist sizes follow the music; songs are ordered so each one flows into the
next (similar sound, tempo and key). `build` replaces only the files it made;
`radio` and `crowd` files stay until you delete them. Reports go to
`data/reports/`.

## Removing it

Delete this folder and the models folder, then `docker rmi playlist-miner`.
Generated playlists are in `mined-playlists`.
