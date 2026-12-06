# CinePulse AI - how to get the .exe

This zip is the **source project**. The Windows `.exe` has to be built on a Windows machine, which
the sandbox I work in is not. You have two ways to get it. **Option A needs nothing installed on
your laptop** - GitHub's free Windows computers do the build for you.

What is already in here: all the code, the face model (`models/blaze_face_short_range.tflite`),
`build_exe.py` (the PyInstaller build), a ready-made GitHub build workflow, and ~170 tests.
`ffmpeg.exe` and the Whisper speech model are downloaded automatically during the build.

---------------------------------------------------------------------------
## OPTION A - GitHub builds it (no installs, works from a slow laptop)

Time: ~15 min of your clicking + 30-60 min of waiting. Needs only a web browser.

1. **Create a free GitHub account** at https://github.com/signup (skip if you have one).
2. **Create a private repository**: top-right "+" -> *New repository* -> name `clipstudio`
   -> choose **Private** -> *Create repository*.
   (Private keeps your code hidden and artifacts private. Free accounts get 2,000 Actions minutes a
   month; Windows minutes count double, and one build is ~60-100 of them.)
3. **Upload the project**: unzip this zip on your laptop. In the new repo click
   *uploading an existing file*, then drag in everything from inside the unzipped folder
   (folders `backend`, `frontend`, `models`, `tests`, `bin`, `.github`, and the files `launcher.py`,
   `build.py`, `build_exe.py`, `requirements-build.txt`, ...). Click *Commit changes*.
   - The browser allows ~100 files per upload; if it complains, upload in two batches
     (e.g. first `tests`, then the rest).
   - **Check the workflow arrived**: the repo must show `.github/workflows/build-windows-exe.yml`.
     Folders starting with a dot are sometimes skipped by drag-and-drop. If it is missing:
     *Add file -> Create new file*, type the name `.github/workflows/build-windows-exe.yml`
     (typing the slashes creates the folders), paste in the contents of that file from the zip, commit.
4. **Run the build**: open the **Actions** tab (click "I understand my workflows, go ahead and enable
   them" if shown) -> click **Build Windows exe** on the left -> **Run workflow** -> green **Run workflow**.
5. **Wait 30-60 minutes.** Click the running job to watch. It installs everything, downloads ffmpeg and
   the models, builds with PyInstaller, then **starts the finished exe and checks it answers**
   (the smoke test) before saving anything.
6. **Download**: when the run is green, scroll to **Artifacts** at the bottom of the run page ->
   click **CinePulseAI-Generative-Portable**. GitHub wraps it once more, so you unzip twice:
   download -> unzip -> inside is `CinePulseAI-Generative-Portable.zip` -> unzip that -> folder `CinePulseAI`.
7. **Run**: open the `CinePulseAI` folder, double-click **CinePulseAI.exe**. Wait 10-40 seconds on
   first start; your browser opens the app. If Windows SmartScreen warns about an unknown publisher:
   *More info -> Run anyway* (it is your own program).
8. **If the run turns red**: open the failed step, copy the last ~40 lines of its log and send them to me.
   Packaging streamlit + mediapipe often needs one or two rounds of fixes - that is normal, and I can't
   run the build myself, so I will need that log.

### Adding Google Drive backup (optional - the app works without it)
Without any Google files the app runs normally and saves clips in the `outputs` folder next to the exe.
To turn Drive backup on, **no Python is needed**:
1. Make a Google Cloud OAuth client (once, ~10 min):
   - https://console.cloud.google.com/ -> new project `CinePulse AI`.
   - *APIs & Services -> Library* -> **Google Drive API** -> Enable.
   - *OAuth consent screen* -> External -> fill app name + your email -> add yourself as a Test user
     -> then click **Publish app** (otherwise Google signs you out every 7 days).
   - *Credentials -> Create credentials -> OAuth client ID -> Desktop app* -> Download JSON.
2. Rename the file to exactly `credentials.json` and put it in the `CinePulseAI` folder next to `CinePulseAI.exe`.
3. In Drive create a folder for clips; open it and copy the ID from the address bar
   (`drive.google.com/drive/folders/`**`THIS_PART`**).
4. Start CinePulseAI.exe, paste the ID in the sidebar, make a clip. The first upload opens a Google
   sign-in page ("unverified app" is normal: *Advanced -> Go to CinePulse AI*). After you approve,
   `token.json` is created in that folder and later uploads need no sign-in.
5. If the upload says the folder was "not found": your Google permission is too narrow to see a folder
   you made by hand. Delete `token.json`, and ask me for the `--full-access` option for the packaged app
   (or run `python backend\uploader.py --auth --full-access` on any PC that has Python and copy the new token.json over).
6. Optional - bake your token into the build so the exe works with zero sign-in: in the repo,
   *Settings -> Secrets and variables -> Actions -> New repository secret*, name `GOOGLE_TOKEN_JSON`,
   value = the full text of a `token.json` you created. **Anyone holding the built folder can then use
   your Drive access** - never share such a build. Revoke any time at
   https://myaccount.google.com/permissions

---------------------------------------------------------------------------
## OPTION B - build on your own Windows PC

Needs a PC that can handle ~5 GB of downloads and a long build.

1. Install **Python 3.12 (64-bit)** from python.org; tick *Add python.exe to PATH*.
2. Unzip to a short path such as `C:\CinePulseAI`, then in PowerShell:
   ```
   cd C:\CinePulseAI
   python -m venv .venv
   .venv\Scripts\Activate.ps1          (if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
   python -m pip install --upgrade pip
   pip install -r requirements-build.txt
   ```
3. Preview the build (changes nothing):  `python build_exe.py --dry-run`
4. Build:  `python build_exe.py`
   It downloads `ffmpeg.exe`, the face model and the Whisper model automatically if missing, then writes
   `dist\CinePulseAI\` and `dist\CinePulseAI-Generative-Portable.zip`.
   - Use `--no-token` to leave `token.json` out. `--no-download` stops all downloads (you must then
     supply `bin\ffmpeg.exe` yourself).
5. Run `dist\CinePulseAI\CinePulseAI.exe` (or send the zip to any Windows laptop).

To run the test-suite too: `pip install pytest playwright`, `playwright install chromium`, then
`python -m unittest discover -s tests -t . -p "test_*.py"`. (Some tests are written for Linux/macOS and
may fail on Windows - they do not affect the build.)

---------------------------------------------------------------------------
## Things to know
- **Offline vs online:** transcription, highlight scoring, face-tracked cropping and merging work with no
  internet. YouTube downloads, the trending-music search and Google Drive upload need internet.
- **Without Google files** the app still launches and works; clips just stay local and the app tells you
  Drive backup is off.
- **If face tracking can't run**, the app falls back to a centre crop and says so.
- **Face tracking** works best with the speaker's face clearly visible (talking-head framing).
- **No console window:** stop the app with *Quit CinePulse AI* in the sidebar; logs are in `cinepulseai.log`.
- **YouTube downloads** depend on yt-dlp staying current; rebuild occasionally to get the newest one.
- The two ffmpeg *source code* archives you sent earlier cannot be used; the build downloads a ready-made
  Windows ffmpeg instead.


## Viral Clip Studio (what the app does)

Paste a YouTube link (or upload a video) and the app cuts the best moments into 9:16 clips, all on the CPU.

- **Burn-in Subtitles** - `backend/subtitle_engine.py` transcribes with faster-whisper (`cpu`, `int8`, word timestamps),
  groups the words into 3-5 word cues and writes a `.srt` and a styled `.ass` (bold white text, black outline, bottom
  centre, kept clear of the Shorts/Reels buttons). `video_engine.burn_subtitles` burns them in with the bundled ffmpeg.
  Pick the font size and colour in the sidebar.
- **Add Trending YouTube Background Music** - `backend/music_finder.py` uses `yt_dlp` search (no API key), ranks the
  top results by views, recency and duration, and caches the chosen track in `storage/music_cache/`. Press
  *Scan Trending Tracks* to pick from the top 5, or let the app use the top one. The music is looped, set to a low
  volume and ducked under the voice (`video_engine.mix_background_music`).
  Needs internet. Popular tracks are usually copyrighted: check the licence before you publish, or upload your own file.
- **Captions and tags** - `backend/social_metadata.py` writes a YouTube Shorts title (under 60 characters), description
  and 10-15 tags (+ #Shorts), an Instagram Reels caption with a call to action and 15-20 hashtags, and a Facebook Reels
  caption with 5-8 hashtags. It works offline; a free Groq or Gemini key (`GROQ_API_KEY` / `GEMINI_API_KEY`) is optional.
- **Meme reactions** (`backend/meme_matcher.py`), **on-screen text reading** (`backend/ocr_engine.py`) and
  **Google Drive backup** (`backend/uploader.py`) are unchanged.

Removed in this version: AI avatars, lip-sync, 3D avatars, the podcast layout, Story Studio / ViMax, Novel2Video,
Episode Studio, generative video and text-to-speech.


## Large uploads (500 MB / 1 GB) and Story Overview

**Upload size.** `.streamlit/config.toml` sets `[server] maxUploadSize = 1024`. The launcher passes
`--server.maxUploadSize` from the sidebar choice (500 MB or 1 GB, saved in `storage/settings.json`,
or `--upload-limit` / env `CINEPULSE_MAX_UPLOAD_MB`). Streamlit reads this only at start-up, so a changed
choice applies after restarting the app. Uploads are copied to disk in 4 MB chunks
(`uploader.save_uploaded_video_streamed`), the in-memory copy is closed and garbage-collected right away.
Streamlit itself still buffers an upload in RAM while it is received; for files that are already on the
computer use the **"Video already on this computer"** path box, which uses the file in place (no copy, no limit,
never deleted). Videos over 20 minutes are transcribed in 10-minute windows to keep memory flat.

**Story Overview.** Tick "Compile Clips into Single Story Overview / Summary Video" (needs 2+ clips).
`backend/story_recap.build_story_overview_video` orders clips by their start time in the source, normalises each
to 1080x1920 / 30 fps / AAC 44.1 kHz stereo, joins them, optionally burns subtitles and mixes music, and the
result gets its own YT/FB/IG captions and tags and is uploaded to Google Drive if connected.
ffmpeg is called directly with argument lists (no shell, no `ffmpeg-python` dependency).

Build: `python build_exe.py` -> `dist/CinePulseAI/` -> `dist/CinePulseAI-StoryRecap-1GB-Portable.zip`
(`.streamlit/config.toml` is bundled and also placed beside the exe).


## AI Generator Lab and the built-in meme / GIF library

**AI Generator Lab (second tab).** Upload one or more clips (or give paths of videos already on the computer), paste a
script, pick a voice and speed and click *Narrate my clips*. `backend/narration_lab.py` turns the script into speech with
`backend/tts_engine.py` (edge-tts: free, no API key, but it needs internet while it speaks) or uses your own narration
audio file (works offline), mixes it over the clip with ffmpeg (the clip's own sound ducks under the voice; level and
ducking are adjustable), optionally burns the script in as subtitles timed to the narration and uploads each result to
Google Drive. If the narration is longer than the clip you choose between holding the last frame or cutting the narration.
With several clips the script is either used on each or spread over them in order. Subtitle timing is spread by word
length, so it is close, not frame-exact.

**Meme library.** Contextual Meme Reactions can use the **Built-In Library**, your **Custom Uploaded Library**, or
**Both Combined** (default in the UI; the backend default stays *custom*, so existing callers behave as before).
* `storage/builtin_memes/` ships in the app: 29 original GIFs / pictures generated with OpenCV + ffmpeg
  (`python backend/builtin_pack.py` rebuilds them), one folder per reaction, plus `manifest.json` (emotion, ReactionGIF-style
  labels humor / shock / celebration / disbelief / applause / neutral, keywords, size, duration). It is read-only.
* `storage/user_memes/` is yours: add `.gif .mp4 .png .jpg` files in the app (or drop them into mood-named folders). An older
  `storage/memes/` folder that already has clips keeps being used.
* GIFs loop (`-ignore_loop 0`) to fill their on-screen slot, pictures are held as stills, everything is scaled and
  normalised to 25 fps by ffmpeg. When both libraries have an equally good match, yours wins.

Build: `python build_exe.py` -> `dist/CinePulseAI/` -> `dist/CinePulseAI-Narrator-MemePack-Portable.zip`
(`storage/builtin_memes` is bundled into `_internal/`; an empty `storage/user_memes/` is created beside the exe).
