"""
narration_lab.py - "AI Generator Lab": narrate a script in the background of the user's own video clips.

  upload clip(s) + paste a script
    -> text-to-speech (edge-tts, free, no API key; needs internet while it speaks) OR your own narration audio file
    -> the narration is mixed over the clip; the clip's own sound is ducked under the voice (or muted / left alone)
    -> optional burned-in subtitles of the script, timed to the narration
    -> optional Google Drive upload of every finished video

CPU only: ffmpeg does all the audio / video work; the picture is copied untouched unless the clip has to be extended to
fit a longer narration (then it is re-encoded once). Nothing here touches the Viral Clip Studio pipeline.

Honest limits: subtitle timing is spread over the narration in proportion to word length (the speech engine does not
return word times here), so it is close but not frame-exact; text-to-speech needs an internet connection (upload your
own narration audio to work fully offline).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

try:
    from . import subtitle_engine, tts_engine, uploader
    from . import video_engine as ve
except ImportError:  # pragma: no cover
    import subtitle_engine
    import tts_engine
    import uploader
    import video_engine as ve

logger = logging.getLogger(__name__)

MAX_SCRIPT_CHARS = 6000
MAX_CLIPS = 12
MIN_ORIGINAL_VOLUME, MAX_ORIGINAL_VOLUME = 0.0, 1.0
LONGER_CHOICES = ("extend", "trim")  # narration longer than the clip: hold the last frame | cut the narration
SPLIT_CHOICES = ("each", "spread")   # several clips: same script on each | script spread over the clips in order
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
ProgressCb = Callable[[str, float], None]


# --------------------------------------------------------------------------- #
# script handling
# --------------------------------------------------------------------------- #
def clean_script(text: str, max_chars: int = MAX_SCRIPT_CHARS) -> str:
    """Whitespace-normalised script; ValueError when empty or too long. Control characters are removed."""
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(text or ""))
    t = re.sub(r"[ \t]+", " ", t.replace("\r\n", "\n").replace("\r", "\n"))
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    if not t:
        raise ValueError("Write or paste the narration script first.")
    if len(t) > max_chars:
        raise ValueError(f"The script is {len(t):,} characters; the limit is {max_chars:,}. Shorten it or split it.")
    return t


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?…])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def allocate_script(script: str, durations: Sequence[float]) -> List[str]:
    """Spread whole sentences over several clips in order, in proportion to each clip's length.
    Every clip gets at least one sentence when there are enough sentences; otherwise the last clips get ''."""
    sentences = split_sentences(script)
    n = len(durations)
    if n <= 1:
        return [" ".join(sentences)] if n == 1 else []
    total = sum(max(0.1, d) for d in durations)
    words = [len(s.split()) or 1 for s in sentences]
    all_words = sum(words)
    out: List[List[str]] = [[] for _ in range(n)]
    clip, filled = 0, 0.0
    quota = [all_words * max(0.1, d) / total for d in durations]
    for s, w in zip(sentences, words):
        remaining_sentences = len(sentences) - sum(len(o) for o in out)
        if clip < n - 1 and out[clip] and filled + w / 2 > quota[clip] and remaining_sentences > 0:
            clip += 1
            filled = 0.0
        out[clip].append(s)
        filled += w
    return [" ".join(o) for o in out]


def timed_words(text: str, duration: float) -> List[dict]:
    """Pseudo word timings for subtitles: the narration's length shared out by word length (+ a pause after sentences)."""
    toks = text.split()
    if not toks or duration <= 0:
        return []
    weights = [len(re.sub(r"\W", "", t)) + 2 + (3 if re.search(r"[.!?…:;]$", t) else 0) for t in toks]
    unit = duration / sum(weights)
    words, t = [], 0.0
    for tok, w in zip(toks, weights):
        spoken = w * unit
        words.append({"word": tok, "start": round(t, 3), "end": round(t + spoken * 0.92, 3), "probability": 1.0})
        t += spoken
    return words


# --------------------------------------------------------------------------- #
# the mix
# --------------------------------------------------------------------------- #
def build_mix_filter(has_original: bool, duck: bool, original_volume: float, narration_volume: float,
                     video_seconds: float, total_seconds: float, trim_narration: bool) -> str:
    """-filter_complex putting the narration (input 1) over the clip's own sound (input 0); output label [aout].

    duck=True: the narration is the sidechain, so the clip's sound drops while the voice speaks and comes back in the
    pauses. original_volume scales the clip's sound first (0 = muted, which removes it entirely)."""
    nv = max(0.0, min(3.0, float(narration_volume)))
    ov = max(MIN_ORIGINAL_VOLUME, min(MAX_ORIGINAL_VOLUME, float(original_volume)))
    cut = f",atrim=0:{video_seconds:.3f},afade=t=out:st={max(0.0, video_seconds - 0.4):.3f}:d=0.4" if trim_narration and video_seconds else ""
    narr = f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume={nv:.3f}{cut}"
    if not has_original or ov <= 0.0:
        return f"{narr}[aout]"
    orig = f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={ov:.3f}"
    if duck:
        return (f"{narr},asplit=2[nm][sc];{orig}[o];"
                "[o][sc]sidechaincompress=threshold=0.02:ratio=12:attack=20:release=500:makeup=1[od];"
                "[od][nm]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]")
    return (f"{narr}[nm];{orig}[o];[o][nm]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[aout]")


def narrate_video(video_path: str, narration_path: str, output_path: str, *, duck: bool = True,
                  original_volume: float = 0.8, narration_volume: float = 1.0, longer: str = "extend",
                  ffmpeg_path: Optional[str] = None) -> dict:
    """Mix the narration audio over the video. Returns {"output_path","duration","video_seconds","narration_seconds",
    "extended","trimmed","original_audio"}."""
    if longer not in LONGER_CHOICES:
        raise ValueError(f"longer must be one of: {', '.join(LONGER_CHOICES)}")
    ff = ve.find_ffmpeg(ffmpeg_path)
    for label, p in (("Video", video_path), ("Narration", narration_path)):
        if not Path(p).is_file():
            raise FileNotFoundError(f"{label} file not found: {p}")
    vinfo = ve._probe_media(ff, video_path)
    ninfo = ve._probe_media(ff, narration_path)
    if not vinfo["has_video"]:
        raise RuntimeError("The video could not be read.")
    if not ninfo["has_audio"]:
        raise RuntimeError("The narration file has no audio.")
    vdur, ndur = float(vinfo["duration"] or 0.0), float(ninfo["duration"] or 0.0)
    trim = longer == "trim" and ndur > vdur + 0.05 > 0
    extend = longer == "extend" and ndur > vdur + 0.05
    total = vdur if (trim or not extend) else ndur + 0.15
    has_original = bool(vinfo["has_audio"]) and float(original_volume) > 0.0
    flt = build_mix_filter(vinfo["has_audio"], duck, original_volume, narration_volume, vdur, total, trim)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(out.stem + ".narrating" + out.suffix)
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-i", str(narration_path)]
    if extend:  # hold the last frame until the narration has finished
        cmd += ["-filter_complex", flt + f";[0:v]tpad=stop_mode=clone:stop_duration={total - vdur:.3f}[vout]",
                "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-filter_complex", flt, "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy"]
    cmd += ["-c:a", "aac", "-b:a", "192k"]
    if total:
        cmd += ["-t", f"{total:.3f}"]
    cmd += ["-movflags", "+faststart", str(tmp_out)]
    try:
        ve._run_ffmpeg(cmd)
    except RuntimeError as exc:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not add the narration: {exc}") from None
    tmp_out.replace(out)
    return {"output_path": str(out.resolve()), "duration": total, "video_seconds": vdur, "narration_seconds": ndur,
            "extended": bool(extend), "trimmed": bool(trim), "original_audio": has_original}


def burn_script_subtitles(video_path: str, script: str, narration_seconds: float, output_path: str,
                          style: Optional[dict] = None, ffmpeg_path: Optional[str] = None) -> dict:
    """Burn the script as subtitles timed to the narration (.srt/.ass are kept beside the output). Returns
    {"output_path","srt","ass","cues"}."""
    ff = ve.find_ffmpeg(ffmpeg_path)
    info = ve._probe_media(ff, video_path)
    size = (info["width"] or 1080, info["height"] or 1920)
    words = timed_words(script, narration_seconds)
    cues = subtitle_engine.cues_for_clip(words, 0.0, max(narration_seconds, 0.5))
    if not cues:
        raise RuntimeError("The script has no words to show.")
    st = style or {}
    sty = subtitle_engine.Style(size_preset=st.get("size", subtitle_engine.DEFAULT_SIZE_PRESET),
                                color_preset=st.get("color", subtitle_engine.DEFAULT_COLOR_PRESET),
                                uppercase=bool(st.get("uppercase", False)))
    base = str(Path(output_path).with_suffix(""))
    files = subtitle_engine.write_subtitle_files(cues, base, size, sty)
    tmp = str(output_path) + ".subs.mp4"
    try:
        ve.burn_subtitles(video_path, files["ass"], tmp, ff)
        os.replace(tmp, output_path)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return {"output_path": str(output_path), "srt": files["srt"], "ass": files["ass"], "cues": len(cues)}


# --------------------------------------------------------------------------- #
# the whole job
# --------------------------------------------------------------------------- #
def _safe_stem(path: str) -> str:
    stem = re.sub(r"[^\w\-]+", "_", Path(str(path)).stem).strip("_")
    return stem[:40] or "clip"


def _emit(progress: Optional[ProgressCb], stage: str, fraction: float) -> None:
    if progress:
        progress(stage, max(0.0, min(1.0, fraction)))


def run_generator_lab(clips: Sequence[str], script: str = "", *, output_dir: str, voice: str = tts_engine.DEFAULT_VOICE,
                      speed_percent: float = 0.0, narration_audio: Optional[str] = None, duck: bool = True,
                      original_volume: float = 0.8, narration_volume: float = 1.0, longer: str = "extend",
                      split: str = "each", subtitles: Optional[dict] = None, folder_id: Optional[str] = None,
                      upload: bool = False, tts_fn: Optional[Callable[..., str]] = None, upload_fn=None,
                      ffmpeg_path: Optional[str] = None, progress: Optional[ProgressCb] = None) -> dict:
    """Narrate `script` over each of `clips` (paths of the user's own videos).

    narration_audio: use this audio file instead of text-to-speech (works offline; the same audio goes on every clip).
    split: "each" = the whole script on every clip; "spread" = the script's sentences shared over the clips in order.
    subtitles: {"enabled","size","color","uppercase"} (same shape as Viral Clip Studio) to burn the script in.
    Returns {"videos": [{source, output_path, narration_path, narration_text, duration, subtitled, subtitle_files,
    drive_link, error}], "warnings": [...], "voice": str}. One failing clip does not stop the others."""
    clips = [str(c) for c in (clips or [])]
    if not clips:
        raise ValueError("Add at least one video clip.")
    if len(clips) > MAX_CLIPS:
        raise ValueError(f"At most {MAX_CLIPS} clips at a time.")
    if split not in SPLIT_CHOICES:
        raise ValueError(f"split must be one of: {', '.join(SPLIT_CHOICES)}")
    if longer not in LONGER_CHOICES:
        raise ValueError(f"longer must be one of: {', '.join(LONGER_CHOICES)}")
    for c in clips:
        if not Path(c).is_file():
            raise FileNotFoundError(f"Clip not found: {c}")
    if narration_audio:
        if Path(narration_audio).suffix.lower() not in AUDIO_EXTENSIONS or not Path(narration_audio).is_file():
            raise ValueError("The narration audio must be an existing " + "/".join(AUDIO_EXTENSIONS) + " file.")
        text = str(script or "").strip()
        text = clean_script(text) if text else ""
    else:
        text = clean_script(script)
        voice = tts_engine.validate_voice(voice)
    warnings: List[str] = []
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ff = ve.find_ffmpeg(ffmpeg_path)
    sub_cfg = subtitles if (subtitles and subtitles.get("enabled")) else None
    if sub_cfg and not text:
        warnings.append("Subtitles need the script text, so they were skipped (you only gave a narration audio file).")
        sub_cfg = None

    durations = [float(ve._probe_media(ff, c)["duration"] or 1.0) for c in clips]
    texts = allocate_script(text, durations) if (split == "spread" and len(clips) > 1 and text) else [text] * len(clips)
    if split == "spread" and narration_audio and len(clips) > 1:
        warnings.append("One narration audio file cannot be split, so it was used on every clip.")

    backup = None
    if upload:
        if not folder_id:
            warnings.append("No Google Drive Folder ID set - the narrated videos were NOT uploaded.")
        elif uploader.drive_status() == "unavailable" and upload_fn is None:
            warnings.append("Google Drive is not connected (no token.json or credentials.json found) - the narrated videos "
                            "were saved on this computer but NOT uploaded.")
        else:
            backup = uploader.DriveBackup(folder_id, upload_fn=upload_fn)
    tts = tts_fn or tts_engine.generate_voiceover_sync
    results: List[dict] = []
    futures = {}
    work = tempfile.mkdtemp(prefix="cp_narr_")
    stamp = re.sub(r"\D", "", str(time.time()))[-8:]
    try:
        for i, clip in enumerate(clips, start=1):
            res = {"source": clip, "output_path": None, "narration_path": None, "narration_text": texts[i - 1],
                   "duration": None, "subtitled": False, "subtitle_files": None, "drive_link": None, "error": None}
            results.append(res)
            lo, hi = (i - 1) / len(clips), i / len(clips)
            try:
                if narration_audio:
                    nfile = str(narration_audio)
                elif not texts[i - 1]:
                    raise RuntimeError("There was no script text left for this clip (fewer sentences than clips).")
                else:
                    _emit(progress, f"Speaking the script for clip {i}", lo + (hi - lo) * 0.10)
                    nfile = tts(texts[i - 1], str(out_root / f"narration_{stamp}_{i}.mp3"), voice=voice,
                                rate=tts_engine.format_rate(speed_percent))
                res["narration_path"] = nfile
                _emit(progress, f"Mixing the narration into clip {i}", lo + (hi - lo) * 0.45)
                target = str(out_root / f"narrated_{stamp}_{i}_{_safe_stem(clip)}.mp4")
                mixed = narrate_video(clip, nfile, target, duck=duck, original_volume=original_volume,
                                      narration_volume=narration_volume, longer=longer, ffmpeg_path=ff)
                res["output_path"], res["duration"] = mixed["output_path"], mixed["duration"]
                if mixed["trimmed"]:
                    warnings.append(f"Clip {i}: the narration was longer than the clip, so its end was cut.")
                if mixed["extended"]:
                    warnings.append(f"Clip {i}: the narration was longer than the clip, so the last frame was held.")
                if sub_cfg and texts[i - 1]:
                    _emit(progress, f"Burning subtitles into clip {i}", lo + (hi - lo) * 0.75)
                    try:
                        sub = burn_script_subtitles(target, texts[i - 1], float(mixed["narration_seconds"]), target, sub_cfg, ff)
                        res["subtitled"], res["subtitle_files"] = True, {"srt": sub["srt"], "ass": sub["ass"]}
                    except Exception as exc:  # noqa: BLE001 - subtitles are optional
                        logger.warning("subtitles failed for clip %d: %s", i, exc)
                        warnings.append(f"Clip {i}: subtitles could not be added ({exc}).")
                if backup is not None:
                    futures[i - 1] = backup.submit(res["output_path"])
            except Exception as exc:  # noqa: BLE001 - one clip must not stop the rest
                logger.warning("narration failed for clip %d: %s", i, exc)
                res["error"] = str(exc)
        for idx, fut in futures.items():
            try:
                results[idx]["drive_link"] = fut.result()
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"Clip {idx + 1}: Google Drive upload failed ({exc}); the file is saved on this computer.")
    finally:
        if backup is not None:
            backup.close()
        shutil.rmtree(work, ignore_errors=True)
    _emit(progress, "Done", 1.0)
    return {"videos": results, "warnings": warnings, "voice": voice if not narration_audio else None}
