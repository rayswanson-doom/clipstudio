"""AI Generator Lab: script narration over the user's own clips (real ffmpeg; text-to-speech is injected so no internet)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import narration_lab as nl  # noqa: E402
import tts_engine  # noqa: E402
import video_engine as ve  # noqa: E402

HAVE_FFMPEG = bool(shutil.which("ffmpeg"))


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def make_clip(path, seconds=4, audio=True, color="0x303030"):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=320x568:r=25:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=f=300:d={seconds}", "-shortest"]
    run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)])


def fake_tts_factory(seconds=2.0, calls=None):
    def fake(text, path, voice=None, rate=None):
        if calls is not None:
            calls.append({"text": text, "voice": voice, "rate": rate})
        run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=f=600:d={seconds}", str(path)])
        return str(path)
    return fake


class ScriptTests(unittest.TestCase):
    def test_clean_script_rules(self):
        self.assertEqual(nl.clean_script("  Hello   world \r\n\r\n\r\n\r\nBye\x00 "), "Hello world\n\nBye")
        with self.assertRaises(ValueError):
            nl.clean_script("   ")
        with self.assertRaises(ValueError):
            nl.clean_script("x" * (nl.MAX_SCRIPT_CHARS + 1))

    def test_spread_keeps_order_and_every_sentence_once(self):
        script = "One. Two two. Three three three. Four four four four. Five. Six six. Seven seven seven."
        parts = nl.allocate_script(script, [10, 10, 10])
        self.assertEqual(" ".join(parts), script)
        self.assertTrue(all(parts))
        longer = nl.allocate_script(script, [30, 5])
        self.assertGreater(len(longer[0]), len(longer[1]))
        self.assertEqual(nl.allocate_script("Just one.", [5, 5]), ["Just one.", ""])
        self.assertEqual(nl.allocate_script("a b", [5]), ["a b"])

    def test_timed_words_fill_the_narration(self):
        w = nl.timed_words("Hello big world.", 3.0)
        self.assertEqual([x["word"] for x in w], ["Hello", "big", "world."])
        self.assertAlmostEqual(w[0]["start"], 0.0)
        self.assertLessEqual(w[-1]["end"], 3.0)
        self.assertGreater(w[-1]["end"], 2.5)
        self.assertTrue(all(a["end"] <= b["start"] + 1e-6 for a, b in zip(w, w[1:])))
        self.assertEqual(nl.timed_words("", 3.0), [])

    def test_filter_graph_variants(self):
        ducked = nl.build_mix_filter(True, True, 0.8, 1.0, 4.0, 4.0, False)
        self.assertIn("sidechaincompress", ducked)
        self.assertIn("[aout]", ducked)
        plain = nl.build_mix_filter(True, False, 0.8, 1.0, 4.0, 4.0, False)
        self.assertNotIn("sidechaincompress", plain)
        self.assertIn("amix", plain)
        self.assertNotIn("[0:a]", nl.build_mix_filter(False, True, 0.8, 1.0, 4.0, 4.0, False))   # clip has no sound
        self.assertNotIn("[0:a]", nl.build_mix_filter(True, True, 0.0, 1.0, 4.0, 4.0, False))     # muted original
        self.assertIn("atrim=0:4.000", nl.build_mix_filter(True, True, 0.8, 1.0, 4.0, 4.0, True))


class VoiceTests(unittest.TestCase):
    def test_voice_and_speed_validation(self):
        self.assertEqual(tts_engine.validate_voice("en-US-AriaNeural"), "en-US-AriaNeural")
        for bad in ("", "../../etc/passwd", "en-US-Aria Neural;rm", "Aria"):
            with self.assertRaises(ValueError):
                tts_engine.validate_voice(bad)
        self.assertEqual(tts_engine.format_rate(0), "+0%")
        self.assertEqual(tts_engine.format_rate(20), "+20%")
        self.assertEqual(tts_engine.format_rate(-30), "-30%")
        self.assertEqual(tts_engine.format_rate(900), "+100%")
        self.assertEqual(tts_engine.format_rate(-900), "-50%")

    def test_generate_voiceover_rejects_bad_input_before_any_network(self):
        import asyncio
        for text, voice in (("", "en-US-AriaNeural"), ("hi", "nope")):
            with self.assertRaises(ValueError):
                asyncio.run(tts_engine.generate_voiceover(text, "/tmp/x.mp3", voice=voice))


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class NarrateTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.clip = self.d / "clip.mp4"
        make_clip(self.clip, 4)

    def narration(self, seconds):
        p = self.d / f"n{seconds}.mp3"
        fake_tts_factory(seconds)("x", str(p))
        return str(p)

    def test_narration_is_mixed_in_and_the_picture_is_copied(self):
        out = self.d / "out.mp4"
        r = nl.narrate_video(str(self.clip), self.narration(2), str(out))
        info = ve._probe_media("ffmpeg", str(out))
        self.assertTrue(info["has_audio"] and info["has_video"])
        self.assertAlmostEqual(info["duration"], 4.0, delta=0.3)
        self.assertFalse(r["extended"] or r["trimmed"])
        self.assertTrue(r["original_audio"])
        self.assertFalse(list(self.d.glob("*.narrating*")))

    def test_ducking_lowers_the_clip_sound_under_the_voice(self):
        def level(path, ss, t):
            p = subprocess.run(["ffmpeg", "-hide_banner", "-ss", str(ss), "-t", str(t), "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
                               capture_output=True, text=True)
            import re
            return float(re.search(r"mean_volume: (-?[\d.]+) dB", p.stderr).group(1))
        narr = self.narration(2)  # voice speaks in the first 2 s of a 4 s clip
        ducked, plain = self.d / "d.mp4", self.d / "p.mp4"
        nl.narrate_video(str(self.clip), narr, str(ducked), duck=True, original_volume=1.0, narration_volume=1.0)
        nl.narrate_video(str(self.clip), narr, str(plain), duck=False, original_volume=1.0, narration_volume=1.0)
        # voice (600 Hz) + clip (300 Hz): while the voice speaks, the ducked mix is quieter than the plain mix
        self.assertLess(level(ducked, 0.2, 1.5), level(plain, 0.2, 1.5))

    def test_clip_without_sound_gets_only_the_narration(self):
        silent = self.d / "silent.mp4"
        make_clip(silent, 3, audio=False)
        out = self.d / "o.mp4"
        r = nl.narrate_video(str(silent), self.narration(2), str(out))
        self.assertTrue(ve._probe_media("ffmpeg", str(out))["has_audio"])
        self.assertFalse(r["original_audio"])

    def test_longer_narration_holds_the_last_frame_or_is_trimmed(self):
        narr = self.narration(6)
        ext, cut = self.d / "e.mp4", self.d / "c.mp4"
        r1 = nl.narrate_video(str(self.clip), narr, str(ext), longer="extend")
        r2 = nl.narrate_video(str(self.clip), narr, str(cut), longer="trim")
        self.assertTrue(r1["extended"] and not r1["trimmed"])
        self.assertTrue(r2["trimmed"] and not r2["extended"])
        self.assertAlmostEqual(ve._probe_media("ffmpeg", str(ext))["duration"], 6.15, delta=0.4)
        self.assertAlmostEqual(ve._probe_media("ffmpeg", str(cut))["duration"], 4.0, delta=0.3)

    def test_bad_inputs(self):
        with self.assertRaises(FileNotFoundError):
            nl.narrate_video(str(self.d / "nope.mp4"), self.narration(1), str(self.d / "o.mp4"))
        with self.assertRaises(ValueError):
            nl.narrate_video(str(self.clip), self.narration(1), str(self.d / "o.mp4"), longer="wrong")
        with self.assertRaises(RuntimeError):  # a video file with no audio track as "narration"
            silent = self.d / "s.mp4"
            make_clip(silent, 2, audio=False)
            nl.narrate_video(str(self.clip), str(silent), str(self.d / "o.mp4"))


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class RunLabTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.a, self.b = self.d / "a.mp4", self.d / "b.mp4"
        make_clip(self.a, 4)
        make_clip(self.b, 4)
        self.out = self.d / "out"

    def test_one_script_over_each_uploaded_clip(self):
        calls = []
        r = nl.run_generator_lab([str(self.a), str(self.b)], "Hello there. This is the story.", output_dir=str(self.out),
                                 voice="en-GB-RyanNeural", speed_percent=15, tts_fn=fake_tts_factory(2, calls))
        self.assertEqual([c["text"] for c in calls], ["Hello there. This is the story."] * 2)
        self.assertTrue(all(c["voice"] == "en-GB-RyanNeural" and c["rate"] == "+15%" for c in calls))
        self.assertEqual(len(r["videos"]), 2)
        for v in r["videos"]:
            self.assertIsNone(v["error"])
            self.assertTrue(os.path.isfile(v["output_path"]))
            self.assertTrue(ve._probe_media("ffmpeg", v["output_path"])["has_audio"])
            self.assertIsNone(v["drive_link"])
        self.assertTrue(self.a.is_file() and self.b.is_file(), "the user's clips are never touched")

    def test_script_spread_over_the_clips_in_order(self):
        calls = []
        nl.run_generator_lab([str(self.a), str(self.b)], "First part. Second part. Third part. Fourth part.", split="spread",
                             output_dir=str(self.out), tts_fn=fake_tts_factory(1, calls))
        self.assertEqual(len(calls), 2)
        self.assertEqual(" ".join(c["text"] for c in calls), "First part. Second part. Third part. Fourth part.")

    def test_subtitles_are_burned_in_and_files_written(self):
        r = nl.run_generator_lab([str(self.a)], "Hello there. This is a narrated clip.", output_dir=str(self.out),
                                 tts_fn=fake_tts_factory(3), subtitles={"enabled": True, "size": "Large", "color": "White"})
        v = r["videos"][0]
        self.assertTrue(v["subtitled"])
        self.assertTrue(os.path.isfile(v["subtitle_files"]["srt"]) and os.path.isfile(v["subtitle_files"]["ass"]))
        self.assertIn("Hello", Path(v["subtitle_files"]["srt"]).read_text(encoding="utf-8"))

    def test_own_narration_audio_works_offline_and_needs_no_tts(self):
        audio = self.d / "mine.mp3"
        fake_tts_factory(2)("x", str(audio))
        boom = mock.Mock(side_effect=AssertionError("tts must not run"))
        r = nl.run_generator_lab([str(self.a)], "", narration_audio=str(audio), output_dir=str(self.out), tts_fn=boom,
                                 subtitles={"enabled": True})
        self.assertIsNone(r["videos"][0]["error"])
        self.assertFalse(r["videos"][0]["subtitled"])
        self.assertTrue(any("Subtitles need the script" in w for w in r["warnings"]))
        self.assertIsNone(r["voice"])

    def test_one_failing_clip_does_not_stop_the_others(self):
        def flaky(text, path, voice=None, rate=None):
            if not getattr(flaky, "n", 0):
                flaky.n = 1
                raise RuntimeError("no internet")
            return fake_tts_factory(2)(text, path)
        r = nl.run_generator_lab([str(self.a), str(self.b)], "Hello.", output_dir=str(self.out), tts_fn=flaky)
        self.assertEqual(r["videos"][0]["error"], "no internet")
        self.assertIsNone(r["videos"][1]["error"])
        self.assertTrue(os.path.isfile(r["videos"][1]["output_path"]))

    def test_drive_upload_and_its_failure_modes(self):
        up = mock.Mock(side_effect=lambda path, folder: f"https://drive/{os.path.basename(path)}")
        r = nl.run_generator_lab([str(self.a)], "Hello.", output_dir=str(self.out), tts_fn=fake_tts_factory(1),
                                 folder_id="F1", upload=True, upload_fn=up)
        self.assertTrue(r["videos"][0]["drive_link"].startswith("https://drive/narrated_"))
        self.assertEqual(up.call_args.args[1], "F1")
        r = nl.run_generator_lab([str(self.a)], "Hello.", output_dir=str(self.out), tts_fn=fake_tts_factory(1), upload=True)
        self.assertTrue(any("No Google Drive Folder ID" in w for w in r["warnings"]))
        bad = mock.Mock(side_effect=PermissionError("denied"))
        with mock.patch.object(nl.uploader, "DriveBackup", wraps=nl.uploader.DriveBackup) as DB:
            r = nl.run_generator_lab([str(self.a)], "Hello.", output_dir=str(self.out), tts_fn=fake_tts_factory(1),
                                     folder_id="F1", upload=True, upload_fn=bad)
        self.assertIsNone(r["videos"][0]["drive_link"])
        self.assertTrue(os.path.isfile(r["videos"][0]["output_path"]), "a failed upload keeps the local file")
        self.assertTrue(any("upload failed" in w for w in r["warnings"]))

    def test_argument_validation(self):
        t = fake_tts_factory(1)
        with self.assertRaises(ValueError):
            nl.run_generator_lab([], "Hello.", output_dir=str(self.out), tts_fn=t)
        with self.assertRaises(FileNotFoundError):
            nl.run_generator_lab([str(self.d / "missing.mp4")], "Hello.", output_dir=str(self.out), tts_fn=t)
        with self.assertRaises(ValueError):
            nl.run_generator_lab([str(self.a)], "   ", output_dir=str(self.out), tts_fn=t)
        with self.assertRaises(ValueError):
            nl.run_generator_lab([str(self.a)], "Hello.", voice="../bad", output_dir=str(self.out), tts_fn=t)
        with self.assertRaises(ValueError):
            nl.run_generator_lab([str(self.a)], "Hello.", split="weird", output_dir=str(self.out), tts_fn=t)
        with self.assertRaises(ValueError):
            nl.run_generator_lab([str(self.a)], "Hello.", narration_audio=str(self.a), output_dir=str(self.out), tts_fn=t)

    def test_no_work_files_are_left_behind(self):
        before = set(os.listdir(tempfile.gettempdir()))
        nl.run_generator_lab([str(self.a)], "Hello.", output_dir=str(self.out), tts_fn=fake_tts_factory(1))
        self.assertFalse([n for n in set(os.listdir(tempfile.gettempdir())) - before if n.startswith("cp_narr_")])


if __name__ == "__main__":
    unittest.main()
