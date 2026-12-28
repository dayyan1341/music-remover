# Music Remover Prototype Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows player that opens local files, YouTube links and Stremio streams with the background music removed while they play.

**Architecture:** One Python process. It loads mpv as a library (libmpv, mpv's own window), and serves mpv a second, full-length sound track over a private local address. Each 3 s piece of that track is read and cleaned only when mpv asks for it.

**Tech Stack:** Python 3.13, uv, NumPy, ONNX Runtime + WebGPU, libmpv, FFmpeg, yt-dlp, pytest.

**Spec:** `ideas/music-remover/design.md` (approved 28 Dec 2026). Measurements: `ideas/music-remover/notes.md`.

**Scope:** the prototype, run from its folder. The public release (installer, licence files, updating yt-dlp, choosing between graphics chips) gets its own plan after the prototype is accepted.

## Global Constraints

- New project folder and git repo: `D:\Projects\music-remover`. Nothing in `research-topic` is imported at run time.
- No PyTorch. Run-time packages only: `numpy`, `onnxruntime==1.32.0`, `onnxruntime-ep-webgpu==0.6.0`, `yt-dlp[default]`. Dev only: `pytest`.
- Sound format everywhere: 44100 Hz, stereo, float32 arrays shaped `[samples, 2]`; served to mpv as raw `s16le` with no header.
- `PIECE = 132300` samples (3 s). Window = 2 pieces (6 s), 50% overlap, triangular fade. A piece needs both windows that cover it; the one-window shortcut was tested and rejected.
- Sound is prepared at most 30 s ahead (`cache-secs=30`).
- The local server listens on `127.0.0.1` only.
- Never unexplained silence: a failed read or clean ends in the original sound plus an on-screen message, or a message alone if there is no original.
- Closing the window ends the process and every FFmpeg child.
- Ask the researcher before each download. Needed: libmpv dev build (32 MB, `mpv-dev-x86_64` from shinchiro/mpv-winbuild-cmake releases) and the packages above.
- `vendor/` (libmpv, `tiger_music.onnx`) and test media are git-ignored.

## Review Focus

1. **A two-hour film:** memory must stay flat, not keep every piece. (Task 3)
2. **Holding the arrow key or dragging the seek bar:** old requests must be dropped so the newest spot plays. (Task 3)
3. **Opening something new while another video plays:** the old track, server and FFmpeg must close. (Task 5)
4. **No sound track, or a live stream with no length:** plays as it is, with a message, no crash. (Task 5)
5. **File names with spaces, Japanese characters or `&`:** open normally. (Task 2)

## File Structure

| File | Responsibility |
|---|---|
| `pyproject.toml` | packages; pytest markers `gpu` and `network`, both skipped by default; `gui-scripts` entry `music-remover = music_remover.app:main` (gives an `.exe` usable with Open with) |
| `src/music_remover/cleaner.py` | 6 s of sound in, music out |
| `src/music_remover/source.py` | find a stream, read it piece by piece |
| `src/music_remover/track.py` | cleaned pieces, served to mpv |
| `src/music_remover/mpv.py` | thin ctypes wrapper around libmpv |
| `src/music_remover/app.py` | connects everything, keys and messages |
| `tests/` | one test file per module, plus `test_play.py` |

Working code to adapt, already measured: `check_onnx.py` (`stft`, `istft`) here, and `helper.py`, `pl.py`, `nt.py`, `hk.py` in the test folder.

---

### Task 1: Project and cleaner

**Files:** Create `pyproject.toml`, `.gitignore`, `src/music_remover/__init__.py`, `src/music_remover/cleaner.py`, `tests/test_cleaner.py`, `tests/data/ref.npz` (from the test folder's `onx/ref.npz`, git-ignored).

**Interfaces:**
- Produces: `RATE = 44100`, `PIECE = 132300`; `class CleanerError(Exception)`; `class Cleaner: __init__(self, model: Path)`; `music(self, window: np.ndarray) -> np.ndarray`, both `[2*PIECE, 2]` float32.

- [ ] **Step 1:** Create the repo, copy `design.md` and this plan to `docs/`, copy the slimmed model to `vendor/tiger_music.onnx`, ask for the downloads, run `uv sync`.
- [ ] **Step 2: Write the failing tests**

```python
def test_matches_pytorch(cleaner, ref):
    for clip in ("valo1", "anime1"):
        got, want = cleaner.music(ref[clip].T), ref[clip + "_m"].T
        assert 10 * np.log10(((got - want) ** 2).mean() / (want ** 2).mean()) < -35

def test_fast_enough(cleaner, ref):
    t = time.perf_counter(); cleaner.music(ref["valo1"].T)
    assert time.perf_counter() - t < 2.0      # second call; live limit is 3 s

def test_missing_model():
    with pytest.raises(CleanerError): Cleaner(Path("nope.onnx"))

def test_no_torch(cleaner): assert "torch" not in sys.modules
```

- [ ] **Step 3:** Run `uv run pytest tests/test_cleaner.py -v`. Expected: FAIL, module missing.
- [ ] **Step 4:** Implement `Cleaner`. Register the WebGPU provider, prefer the NVIDIA device (vendor `0x10de`), otherwise the first GPU device; run one silent window so the first real one is not slow. No GPU, or any runtime error, becomes `CleanerError`.
- [ ] **Step 5:** Run the tests again. Expected: 4 passed.
- [ ] **Step 6: Researcher listens.** Clean `valo1`, `anime1` and `film1` with this `Cleaner`, build a blind page against the PyTorch versions with the existing `page.py`. **Stop until rated.** If WebGPU is worse, switch the provider to DirectML in `cleaner.py` and repeat Steps 5 and 6.
- [ ] **Step 7:** Commit `feat: clean sound with TIGER without PyTorch`.

### Task 2: Sources

**Files:** Create `src/music_remover/source.py`, `tests/test_source.py`.

**Interfaces:**
- Consumes: `RATE`, `PIECE`.
- Produces:
  - `class SourceError(Exception)`
  - `@dataclass(frozen=True) class Source: url: str; stream: int = -1; ffmpeg_args: tuple[str, ...] = ()` (`stream` is FFmpeg's stream index; -1 = first sound track)
  - `@dataclass(frozen=True) class YouTube: title: str; duration: float; video_url: str; user_agent: str; sound: Source`
  - `is_youtube(url: str) -> bool`; `find_youtube(url: str) -> YouTube`
  - `class PieceReader: __init__(self, source: Source, duration: float, refresh: Callable[[], Source] | None = None)`; `read(self, k: int) -> np.ndarray` `[PIECE, 2]`; `close(self) -> None`

- [ ] **Step 1: Write the failing tests** (fixture makes a 20 s two-language file named `映画 & test.mkv` with FFmpeg: stream 1 = 440 Hz, stream 2 = 880 Hz)

```python
def test_reads_any_piece_in_any_order(media):    # 5, 0, 1 equal a straight decode, within 1e-3
def test_reads_chosen_language(media):           # stream=2 -> strongest tone is 880 Hz
def test_last_piece_padded_with_silence(media):  # k=6 (18-21 s): sound until 20 s, zeros after
def test_failure_is_an_error_not_silence():      # url "missing.mkv" -> SourceError
def test_refresh_used_after_refusal(media):      # bad source + refresh returning a good one -> sound
def test_close_ends_ffmpeg(media):               # child process has exited after close()

@pytest.mark.parametrize("url,yes", [
    ("https://www.youtube.com/watch?v=l5f_8yfMPTA", True), ("https://youtu.be/l5f_8yfMPTA", True),
    ("https://notyoutube.com/watch?v=x", False), ("http://127.0.0.1:11470/abc/1", False), (r"C:\a.mkv", False)])
def test_is_youtube(url, yes): assert is_youtube(url) is yes

@pytest.mark.network
def test_find_youtube():   # l5f_8yfMPTA: duration about 1649 s, and piece 100 is not silent
```

- [ ] **Step 2:** Run `uv run pytest tests/test_source.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `PieceReader`. Keep one FFmpeg running for pieces in order; restart it with `-ss` for any other piece. Keep the last 4 pieces. A short read before the final piece is a failure: 3 tries with 0.3 s and 0.6 s waits, the last after `refresh()` when given, then `SourceError`. Start FFmpeg with no console window.
- [ ] **Step 4:** Implement `find_youtube` with the yt-dlp Python package: format `bv*[height<=1080]+ba/b`, Node as its JavaScript runtime. Sound source args: `-request_size 1048576` plus yt-dlp's own headers. Match hosts exactly (`youtube.com`, its subdomains, `youtu.be`). Any yt-dlp error, or a missing length, becomes `SourceError` with a one-line reason.
- [ ] **Step 5:** Run the tests, including `-m network`. Expected: all pass.
- [ ] **Step 6:** Commit `feat: read files, streams and YouTube piece by piece`.

### Task 3: Cleaned track

**Files:** Create `src/music_remover/track.py`, `tests/test_track.py`.

**Interfaces:**
- Consumes: `PieceReader.read`, `Cleaner.music`, `CleanerError`, `SourceError`.
- Produces: `class Track: __init__(self, reader, duration: float, cleaner: Cleaner | None, on_error: Callable[[str], None])`; `url: str`; `piece(self, k: int) -> bytes` (`PIECE * 4` bytes); `close(self) -> None`. `cleaner=None` serves the original sound.

- [ ] **Step 1: Write the failing tests** (fake reader; fake cleaner that returns half the input as music)

```python
def test_piece_is_sound_minus_music(track):        # equals 0.5 * input within 1/32767 * 2
def test_no_seam_between_pieces(track):            # pieces 0..3 joined equal 0.5 * input
def test_original_when_no_cleaner(reader):         # equals input
def test_range_request(track):                     # bytes=1000-1999 -> 206, 1000 right bytes, "Connection: close"
def test_length_matches_duration(track):           # Content-Range total == int(duration * 44100) * 4
def test_wrong_address_refused(track):             # path without the secret part -> 404
def test_new_request_stops_old_one(slow_track):    # old connection ends; far piece served within 3 piece-times
def test_two_hours_stays_small(track):             # pieces 0..2399 asked for: at most 100 kept
def test_error_reported_once(broken_track):        # on_error called once, connection closed, no zeros sent
def test_close_frees_port(track):                  # connecting after close() fails
```

- [ ] **Step 2:** Run `uv run pytest tests/test_track.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `Track`. `ThreadingHTTPServer` on `127.0.0.1`, port 0, path `/<secrets.token_urlsafe(16)>`. Piece `k` = input minus the faded second half of window `k-1` minus the faded first half of window `k`; before the start counts as zeros. One lock around cleaning. Keep the latest 100 finished pieces and the latest 2 windows. Every response sends `Connection: close` (without it mpv's jumps hang).
- [ ] **Step 4:** Run the tests. Expected: 10 passed.
- [ ] **Step 5:** Commit `feat: serve cleaned sound on demand`.

### Task 4: mpv wrapper

**Files:** Create `src/music_remover/mpv.py`, `tests/test_mpv.py`.

**Interfaces:**
- Produces: `class Mpv: __init__(self, **options)`; `command(self, *args) -> None` (raises `MpvError`); `get(self, name: str) -> str | None`; `set(self, name: str, value) -> None`; `add_hook(self, name: str) -> None`; `observe(self, name: str) -> None`; `events(self) -> Iterator[tuple[str, dict]]`; `continue_hook(self, id: int) -> None`; `close(self) -> None`. Event names: `hook` (`name`, `id`), `message` (`args`), `property` (`name`, `value`), `end-file` (`reason`), `shutdown`.

- [ ] **Step 1: Write the failing tests** (options `vo=null`, `ao=null`)

```python
def test_plays_file(media):               # time-pos grows
def test_preloaded_hook_knows_length(media):  # on_preloaded arrives, duration about 20
def test_key_sends_message(media):        # keybind c "script-message toggle", keypress c -> message ["toggle"]
def test_bad_option_raises():             # MpvError
def test_quit_ends_events(media):         # "quit" -> shutdown, iterator stops
```

- [ ] **Step 2:** Run `uv run pytest tests/test_mpv.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement with ctypes on `vendor/libmpv-2.dll`, adapting `pl.py` and `hk.py`. Declare argument and return types for every function used.
- [ ] **Step 4:** Run the tests. Expected: 5 passed.
- [ ] **Step 5:** Commit `feat: control mpv from Python`.

### Task 5: The player

**Files:** Create `src/music_remover/app.py`, `tests/test_play.py`, `README.md`.

**Interfaces:**
- Consumes: everything above.
- Produces: `class Player: __init__(self, cleaner: Cleaner | None, **mpv_options)`; `open(self, target: str) -> None`; `run(self) -> None`; `main() -> None`.

**Behaviour the tests pin:**
- mpv options: `osc=yes`, `input-default-bindings=yes`, `input-vo-keyboard=yes`, `idle=yes`, `force-window=yes`, `hr-seek=yes`, `cache=yes`, `cache-secs=30`, `audio-demuxer=+rawaudio` with 44100 / 2 / `s16le`.
- `on_load` hook: for a YouTube link, call `find_youtube`, set `stream-open-filename` to its picture stream, its `user_agent`, `stream-lavf-o=request_size=10485760`, and the window title. Reset these for the next file.
- `on_preloaded` hook: add the cleaned track (`audio-add <url> select "Music removed"`). For YouTube also add an `Original` track, served by a `Track` with no cleaner; both readers get `refresh=lambda: find_youtube(url).sound`. For files and Stremio, `Source.stream` is the selected track's `ff-index`.
- Keys: `c` switches cleaned and original; `Ctrl+V` opens the clipboard text if it is an `http`/`https` link or an existing file, otherwise shows `Nothing to open in the clipboard`.
- Messages, exact text: `Music removed`, `Original sound`, `Finding video...`, `Cleaning failed, playing original sound`, `YouTube refused the sound. Paste the link again.`, `No usable graphics card, playing original sound`, `Can't clean this stream, playing original sound`.

- [ ] **Step 1: Write the failing tests** (`vo=null`, `ao=null`; fake cleaner except where marked `gpu`)

```python
def test_starts_cleaned(player, media):              # selected track title == "Music removed"
def test_key_switches_both_ways(player, media):      # c -> original, c -> cleaned; time-pos keeps growing within 0.5 s
def test_follows_language(player, media):            # choose track 2 -> cleaned track now made from stream 2, and selected
def test_opening_another_closes_first(player, media):  # first Track port closed, first FFmpeg gone
def test_failure_falls_back(player, media):          # twice: cleaner raises, then reader raises, mid-play -> original selected, message shown, still playing
def test_no_cleaner(media):                          # Player(None) plays original, message shown
def test_no_sound_track(player, silent_video):       # plays, no crash
def test_no_length(player, endless_stream):          # plays original, "Can't clean this stream..." shown
def test_paste_rejects_other_text(player):           # "hello" -> message, nothing loaded
def test_quit_leaves_nothing(player, media):         # run() returns, no child processes, port closed

@pytest.mark.gpu
def test_jumps_stay_in_sync(real_player, long_media):  # 600, 1300, 200: playing within 8 s each, abs(avsync) < 0.05
@pytest.mark.gpu
@pytest.mark.network
def test_youtube_start_and_jump(real_player):        # l5f_8yfMPTA: starts, jumps to 577, cleaned piece not silent
```

- [ ] **Step 2:** Run `uv run pytest tests/test_play.py -v`. Expected: FAIL.
- [ ] **Step 3:** Implement `Player` and `main`. `main` loads the cleaner while the window is already open; a file opened before it is ready waits in the hook. `main` takes one optional file or link argument.
- [ ] **Step 4:** Measure the pause when switching back to cleaned sound (0.3 to 0.5 s seen in testing). If `test_key_switches_both_ways` fails, use superpowers:systematic-debugging before changing anything.
- [ ] **Step 5:** Run `uv run pytest -v`, then with `-m "gpu or network"`. Expected: all pass.
- [ ] **Step 6:** Write `README.md`: how to start, open the three sources, the two keys, and what does not work (Netflix, live streams, surround plays in stereo, needs a proper graphics card).
- [ ] **Step 7:** Commit `feat: player with live music removal`.

### Task 6: Real use

**Files:** Modify `README.md`; fixes go to the module that owns the problem, each with a test.

- [ ] **Step 1:** Play a full-length film file start to end at normal speed with `ao=null`. Record `avsync`, dropped frames and process memory each minute. Pass: `abs(avsync) < 0.05` throughout, memory flat after the first 10 minutes. Run it in the background.
- [ ] **Step 2: Researcher sets up Stremio:** external player = M3U playlist, `.m3u` opens with `.venv\Scripts\music-remover.exe`. Play one stream of their choice, jump twice.
- [ ] **Step 3: Researcher watches** one Valorant video, one anime episode and one film, with real picture and sound. Ask: any music left, anything missing, any annoying waits?
- [ ] **Step 4:** Fix what they report, or list it in `README.md` if they accept it.
- [ ] **Step 5:** Commit. Ask before deleting the old 4 GB test folder. Update `STATUS.md` and `notes.md` in `research-topic` with the new location.

**Done when** the design's four "Done when" points hold.
