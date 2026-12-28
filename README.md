# Music Remover

Plays videos with the background music removed while you watch. Voices and real sounds stay.

## Start

Double-click `.venv\Scripts\music-remover.exe`, or run `uv run music-remover "file or link"`.

| Source | How |
|---|---|
| File | Drop it on the window, or right-click the file > Open with > `music-remover.exe` |
| YouTube | Copy the link, press Ctrl+V in the window |
| Stremio | Settings > Player > external player: M3U playlist. Open `.m3u` files with `music-remover.exe` |

| Key | Does |
|---|---|
| C | Switch between cleaned and original sound |
| Ctrl+V | Open the copied link or file |
| Space, arrows, F, Q | Pause, jump, full screen, quit (mpv's usual keys) |

The first 10 seconds or so after starting are spent loading TIGER. Files start within a few seconds and YouTube within about 10; long jumps take about 4 to 6 seconds.

## Doesn't work

- Netflix and other protected services, and live streams (these play with their original sound if they open at all).
- Without a proper graphics card. Tested only on an RTX 4060; a built-in Radeon 780M was too slow.
- Surround sound plays in stereo.

If YouTube stops working, update its reader: `uv lock --upgrade-package yt-dlp --upgrade-package yt-dlp-ejs` and `uv sync`.

## Set up on a new machine

Needs Windows, [uv](https://docs.astral.sh/uv/), FFmpeg and Node on the PATH, then `uv sync`. Put two files in `vendor\`:
- `libmpv-2.dll` from an `mpv-dev-x86_64` build (github.com/shinchiro/mpv-winbuild-cmake)
- `tiger_music.onnx`, converted from huggingface.co/JusperLee/TIGER-DnR

Tests: `uv run pytest`, and `uv run pytest -m "gpu or network"`.
