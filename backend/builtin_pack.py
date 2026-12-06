"""
builtin_pack.py - writes the built-in reaction pack (storage/builtin_memes/) with CPU-only tools: OpenCV draws the
frames, ffmpeg makes the looping GIFs. Everything is original artwork made on the spot (no downloads, no API key, no
third-party assets), so it can ship inside the .exe.

Layout (the categorised folder idea of favourite-gifs-and-memes: one folder per reaction, GIFs animated, stills static):

    storage/builtin_memes/
        manifest.json                 emotion/label metadata (ReactionGIF-style labels: humor, shock, celebration,
                                      disbelief, applause, neutral) + size/duration so nothing is probed at run time
        README.txt
        laugh/ shock/ sad/ angry/ cringe/ confused/ win/ love/ fear/ cool/   *.gif   (+ a few *.png stills)

Run it yourself:  python backend/builtin_pack.py [folder]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

try:
    from . import meme_matcher as mm
    from . import video_engine as ve
except ImportError:  # pragma: no cover
    import meme_matcher as mm
    import video_engine as ve

SIZE = 240
FPS = 12
SECONDS = 1.8

# (emotion, reaction label, caption, background variant, extra keywords)
GIFS = [
    ("laugh", "humor", "LOL", 0, ["lol", "funny", "haha"]),
    ("laugh", "humor", "HAHA", 2, ["hilarious", "joke"]),
    ("laugh", "humor", "DEAD", 4, ["dying", "cracking up"]),
    ("shock", "shock", "OMG!", 0, ["omg", "wow", "no way"]),
    ("shock", "shock", "WHAT?!", 3, ["unbelievable", "whoa"]),
    ("sad", "neutral", "sad...", 0, ["cry", "sad"]),
    ("sad", "neutral", "oof", 3, ["disappointed", "oof"]),
    ("angry", "shock", "GRR", 0, ["angry", "mad", "rage"]),
    ("angry", "shock", "NOPE", 3, ["furious", "hate"]),
    ("cringe", "disbelief", "yikes", 0, ["yikes", "awkward", "facepalm"]),
    ("cringe", "disbelief", "oops", 3, ["fail", "mistake"]),
    ("confused", "disbelief", "huh?", 0, ["huh", "confused", "what"]),
    ("confused", "disbelief", "really?", 2, ["seriously", "doubt"]),
    ("confused", "disbelief", "hmm...", 4, ["thinking", "hmm"]),
    ("win", "celebration", "YES!", 0, ["win", "victory", "yes"]),
    ("win", "celebration", "WINNER", 3, ["champion", "success"]),
    ("win", "celebration", "party!", 5, ["celebrate", "party"]),
    ("win", "applause", "*clap*", 1, ["applause", "clap", "bravo"]),
    ("win", "applause", "bravo!", 4, ["cheer", "well done"]),
    ("love", "celebration", "aww", 0, ["love", "cute", "aww"]),
    ("love", "celebration", "<3", 3, ["heart", "adorable"]),
    ("fear", "shock", "eek", 0, ["scared", "afraid"]),
    ("fear", "shock", "help!", 3, ["panic", "nervous"]),
    ("cool", "neutral", "cool", 0, ["cool", "smooth", "boss"]),
    ("cool", "neutral", "ok.", 3, ["ok", "fine", "neutral"]),
    ("cool", "neutral", "meh", 5, ["meh", "shrug", "whatever"]),
]
STILLS = [  # (emotion, label, caption, variant, keywords) saved as .png
    ("shock", "shock", "OMG!", 1, ["omg", "wow"]),
    ("cool", "neutral", "deal with it", 2, ["sunglasses", "deal with it"]),
    ("love", "celebration", "aww", 2, ["love", "heart"]),
]


def _slug(text: str) -> str:
    keep = "".join(ch.lower() if ch.isalnum() else "-" for ch in text).strip("-")
    return "-".join(p for p in keep.split("-") if p) or "reaction"


def _write_gif(ff: str, target: Path, emotion: str, caption: str, variant: int) -> None:
    n = max(2, int(FPS * SECONDS))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE}x{SIZE}",
           "-r", str(FPS), "-i", "-", "-filter_complex", "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
           "-loop", "0", str(target)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
    try:
        for k in range(n):
            proc.stdin.write(mm._draw_reaction_frame(emotion, caption, k / FPS, SIZE, variant).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait(timeout=120)
    except Exception:
        proc.kill()
        target.unlink(missing_ok=True)
        raise
    finally:
        if proc.stderr:
            proc.stderr.close()
    if code != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg could not write {target.name}: {err[-300:]}")


def build_builtin_pack(folder: Optional[str] = None, ffmpeg_path: Optional[str] = None, overwrite: bool = False) -> dict:
    """Create the pack + manifest.json (+ README.txt) in `folder` (default: storage/builtin_memes). Existing files are kept
    unless overwrite=True. Returns {"folder","created","total"}."""
    import cv2

    ff = ve.find_ffmpeg(ffmpeg_path)
    root = Path(folder) if folder else mm.default_builtin_dir()
    root.mkdir(parents=True, exist_ok=True)
    files: List[dict] = []
    created = 0
    counts: Dict[str, int] = {}
    for kind, specs in (("gif", GIFS), ("png", STILLS)):
        for emotion, label, caption, variant, words in specs:
            counts[emotion] = counts.get(emotion, 0) + 1
            name = f"{emotion}_{counts[emotion]:02d}_{_slug(caption)}.{kind}"
            rel = f"{emotion}/{name}"
            target = root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if overwrite or not target.is_file():
                if kind == "gif":
                    _write_gif(ff, target, emotion, caption, variant)
                else:
                    cv2.imwrite(str(target), mm._draw_reaction_frame(emotion, caption, 0.35, SIZE, variant))
                created += 1
            files.append({"file": rel, "type": kind, "emotion": emotion, "labels": [label],
                          "keywords": [emotion, label] + words, "description": f"{caption} - {emotion} reaction ({label})",
                          "width": SIZE, "height": SIZE, "duration": SECONDS if kind == "gif" else mm.IMAGE_SECONDS,
                          "has_audio": False})
    manifest = {"version": 1, "name": "CinePulse AI built-in reactions",
                "license": "Original artwork generated by CinePulse AI; free to use, no attribution needed.",
                "labels": mm.LABEL_TO_EMOTION, "files": files}
    (root / mm.BUILTIN_MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (root / "README.txt").write_text(
        "CinePulse AI built-in reaction pack (original, generated locally - no downloads, no API key).\n"
        "One folder per reaction; .gif are animated loops, .png are stills. manifest.json lists every file with its emotion,\n"
        "reaction labels (humor, shock, celebration, disbelief, applause, neutral) and keywords.\n"
        "This folder is read-only for the app. Add your own files in the app (Contextual meme reactions > Custom library)\n"
        "or drop them into storage/user_memes/.\n", encoding="utf-8")
    return {"folder": str(root), "created": created, "total": len(files)}


if __name__ == "__main__":
    out = build_builtin_pack(sys.argv[1] if len(sys.argv) > 1 else None, overwrite="--overwrite" in sys.argv)
    print(out)
