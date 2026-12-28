# Player design (approved 28 Dec 2026; packaging approved the same day)

Evidence for everything here is in `notes.md`. Items marked **(my call)** were not discussed yet.

## Why
Background music makes the researcher avoid some Valorant creators and skip scenes in anime, series and films. The player removes the music while keeping voices and real sounds.

## Goals
- Play YouTube links, Stremio streams and local files with the music removed.
- No waiting for a full download or full processing.
- Voices and real sounds stay as good as in the listening tests (full TIGER).
- One key switches between cleaned and original sound.

## Not included
Phone, Netflix and other protected streams, live streams, browsing YouTube or Stremio inside the player, saving cleaned copies, training a model.

## Must never happen
- Silence without an explanation.
- Sound drifting away from the picture.
- Anything still running after the window closes.

## Approaches considered
| Approach | Trade-off |
|---|---|
| **Helper with mpv (picked by the researcher)** | One extra program; jumping, sync and switching passed the test on all three sources |
| Helper with VLC | Already installed, but froze on long jumps; we would have to rebuild jumping and the controls |
| Own app window with mpv inside | Feels most like an app, much more interface work; can be added later on the same helper |

## How it works
```
link / file / Stremio stream
   |-- picture + original sound --------------> mpv window
   '-- sound only --> helper --> TIGER ------> mpv, as a second sound track
```
1. The helper opens the source a second time, for its sound only, and reads it in small pieces.
2. TIGER cleans 6 s windows that overlap by half. One new 3 s piece takes about 0.75 s on the RTX 4060.
3. mpv sees a sound track of the full length. The helper makes each part only when mpv asks for it, up to 30 s ahead.
4. A jump makes the helper drop old work and start at the new spot.

## Using it (my call)
- **Local file:** drop it on the player or use Open with.
- **YouTube:** copy the link, press Ctrl+V in the player.
- **Stremio:** set its external player to the M3U playlist option; the playlist opens in the player.
- The window is mpv's own, with its normal seek bar. One key switches cleaned and original; a short message on the picture says which is on.
- It starts in cleaned mode.

## Behaviour that needs care
- **Several languages:** the helper cleans the language that is selected and follows a change. Anime files often carry two. *(my call)*
- **Surround sound:** mixed down to stereo, because TIGER was only tested in stereo.
- **Source refuses or drops:** retry, then switch to the original sound and say so on the picture. YouTube did this once in testing.
- **Cleaning falls behind** (for example, a game using the graphics card): mpv pauses and buffers.
- **No usable graphics card:** play the original sound and say so.
- **Private by default:** the helper listens only on this laptop.

## What gets installed
This describes the PyTorch version; the packaging section below replaces it (test passed). mpv, yt-dlp with its YouTube solver, and Python with the graphics-card tools TIGER needs. mpv is a 35 MB download. TIGER is 17 MB. The Python and graphics-card tools take about 3.5 GB on disk [measured on the test copy]; most of it is the graphics-card part. The test copy can be reused where possible instead of downloading again *(my call)*, and the rest of the test folder deleted once the researcher agrees. Each download is asked for first.

## Architecture and packaging (approved 28 Dec 2026)
Asked for: a prototype for the researcher, later some form of release, and no dependence on PyTorch.

One program, four parts. The prototype and the release use the same code; only the wrapping differs.

| Part | Job | Built on |
|---|---|---|
| Launcher | takes a link, file or playlist; starts and closes everything | our Python |
| Source reader | finds the stream, reads sound in small pieces, retries | yt-dlp, FFmpeg |
| Cleaner | one function: 6 s of sound in, music out | ONNX Runtime + one TIGER file |
| Player | picture, seek bar, key, messages | mpv |

- **PyTorch is only needed once, on the maker's side, to convert the model.** Users never install it.
- Prototype: run from a folder on the laptop. Release: a zip or installer with everything inside.
- Engine: ONNX Runtime with WebGPU *(my call)*: faster and quicker to load than DirectML here, and newer. DirectML gives a closer copy and is the spare. Speeds in `notes.md`.
- Needs a proper graphics card. The laptop's built-in AMD chip was too slow.
- Rejected for now: rewriting in Rust or C++ (smaller download, much more work); it can replace parts later.

## Done when
- All three sources start, jump, switch and close correctly with real sound and picture on screen.
- A full film plays to the end without the sound drifting.
- A forced refusal ends in original sound plus a message, never silence.
- The researcher watches one Valorant video, one anime episode and one film and is happy with them.

## Left to the builder
File layout, key choice, message wording, and how the Stremio playlist file is linked to the player.
