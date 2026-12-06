"""Built-in meme / GIF library + custom library: shipped pack, manifest, combined matching, GIF / picture splicing."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import builtin_pack  # noqa: E402
import meme_matcher as M  # noqa: E402
import video_engine as ve  # noqa: E402

PACK = ROOT / "storage" / "builtin_memes"
HAVE_FFMPEG = bool(shutil.which("ffmpeg"))
SIX_LABELS = {"humor", "shock", "celebration", "disbelief", "applause", "neutral"}


def flat_video(path, seconds=8, color="0x202020"):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"color=c={color}:s=360x640:r=25:d={seconds}",
                    "-f", "lavfi", "-i", f"sine=f=200:d={seconds}", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)


def mean_luma(video, at):
    p = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", str(at), "-i", str(video), "-frames:v", "1", "-vf", "scale=1:1,format=gray",
                        "-f", "rawvideo", "-"], capture_output=True, check=True)
    return p.stdout[0]


class ShippedPackTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))

    def test_manifest_describes_real_files_with_the_reaction_labels(self):
        files = self.manifest["files"]
        self.assertGreaterEqual(len(files), 20)
        labels = {x for f in files for x in f["labels"]}
        self.assertEqual(labels, SIX_LABELS)
        self.assertEqual(set(self.manifest["labels"]), SIX_LABELS)
        for f in files:
            p = PACK / f["file"]
            self.assertTrue(p.is_file(), f["file"])
            self.assertIn(f["emotion"], M.EMOTIONS)
            self.assertTrue(f["file"].startswith(f["emotion"] + "/"))  # categorised folders
            self.assertIn(p.suffix, (".gif", ".png"))
            self.assertEqual(f["type"], p.suffix[1:])
        self.assertEqual({f["emotion"] for f in files}, set(M.EMOTIONS))  # every emotion has something

    def test_gifs_are_real_animated_gifs_and_pack_is_small(self):
        gifs = [PACK / f["file"] for f in self.manifest["files"] if f["type"] == "gif"]
        self.assertGreaterEqual(len(gifs), 20)
        for g in gifs:
            self.assertEqual(g.read_bytes()[:6], b"GIF89a")
        total = sum(p.stat().st_size for p in PACK.rglob("*") if p.is_file())
        self.assertLess(total, 8 * 1024 * 1024)  # light enough to ship inside the exe

    def test_no_ffmpeg_is_needed_to_load_the_pack(self):
        with mock.patch.object(ve, "find_ffmpeg", side_effect=AssertionError("must not probe")), \
                mock.patch.object(ve, "_probe_media", side_effect=AssertionError("must not probe")):
            lib = M.BuiltinLibrary(str(PACK)).scan()
        self.assertEqual(len(lib.clips), len(self.manifest["files"]))
        self.assertEqual(lib.failed, [])
        by = {c["name"]: c for c in lib.clips}
        lol = by["laugh_01_lol.gif"]
        self.assertIn("laugh", lol["emotions"])
        self.assertEqual((lol["kind"], lol["loops"], lol["source"], lol["has_audio"]), ("gif", True, "builtin", False))
        self.assertEqual(by["cool_04_deal-with-it.png"]["kind"], "image")
        applause = by["win_04_clap.gif"]
        self.assertIn("applause", applause["labels"])
        self.assertIn("win", applause["emotions"])
        self.assertIn("confused", by["confused_01_huh.gif"]["emotions"])  # label 'disbelief' -> confused

    def test_default_dirs_and_overrides(self):
        self.assertEqual(M.default_builtin_dir().resolve(), PACK.resolve())
        with mock.patch.dict(os.environ, {"CINEPULSE_BUILTIN_MEMES": "/tmp/x_builtin"}):
            self.assertEqual(M.default_builtin_dir(), Path("/tmp/x_builtin"))


class ManifestSafetyTests(unittest.TestCase):
    def test_bad_entries_are_rejected_not_followed(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "ok").mkdir()
        shutil.copy(PACK / "laugh" / "laugh_01_lol.gif", d / "ok" / "a.gif")
        outside = d.parent / "outside_secret.gif"
        outside.write_bytes(b"GIF89a")
        self.addCleanup(outside.unlink, True)
        entries = [{"file": "ok/a.gif", "emotion": "laugh"}, {"file": "../outside_secret.gif", "emotion": "laugh"},
                   {"file": "ok/missing.gif", "emotion": "laugh"}, {"file": "ok/a.exe", "emotion": "laugh"}, {"emotion": "laugh"}]
        (d / "manifest.json").write_text(json.dumps({"files": entries}), encoding="utf-8")
        lib = M.BuiltinLibrary(str(d)).scan()
        self.assertEqual([c["rel"] for c in lib.clips], ["ok/a.gif"])
        reasons = " | ".join(f["reason"] for f in lib.failed)
        self.assertEqual(len(lib.failed), 4)
        self.assertIn("missing on disk", reasons)
        self.assertIn("bad manifest entry", reasons)

    def test_missing_or_broken_manifest_gives_an_empty_library(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        self.assertEqual(M.BuiltinLibrary(str(d)).scan().clips, [])
        (d / "manifest.json").write_text("{not json", encoding="utf-8")
        self.assertEqual(M.BuiltinLibrary(str(d)).scan().clips, [])

    def test_builtin_library_is_read_only(self):
        lib = M.BuiltinLibrary(str(PACK)).scan()
        with self.assertRaises(ValueError):
            lib.add_file("x.gif", b"GIF89a")
        self.assertFalse(lib.remove("laugh/laugh_01_lol.gif"))
        self.assertTrue((PACK / "laugh" / "laugh_01_lol.gif").is_file())


class SettingsTests(unittest.TestCase):
    def test_source_defaults_to_custom_so_existing_behaviour_is_unchanged(self):
        self.assertEqual(M.MemeSettings().source, "custom")
        self.assertEqual(M.MemeSettings.from_dict({"enabled": True}).source, "custom")
        for s in M.SOURCES:
            self.assertEqual(M.MemeSettings.from_dict({"source": s}).source, s)
        with self.assertRaises(ValueError):
            M.MemeSettings.from_dict({"source": "cloud"})

    def test_open_library_picks_the_right_class(self):
        self.assertIsInstance(M.open_library(M.MemeSettings(source="custom", library_dir="/tmp/zz_c")), M.MemeLibrary)
        self.assertIsInstance(M.open_library(M.MemeSettings(source="builtin")), M.BuiltinLibrary)
        self.assertIsInstance(M.open_library(M.MemeSettings(source="both", library_dir="/tmp/zz_c")), M.CombinedLibrary)

    def test_default_custom_dir_is_user_memes_and_keeps_an_old_memes_folder(self):
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base, True)
        with mock.patch.object(M, "_app_base", return_value=base), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CINEPULSE_MEMES", None)
            self.assertEqual(M.default_meme_dir(), base / "storage" / "user_memes")
        base2 = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base2, True)
        (base2 / "storage" / "memes" / "laugh").mkdir(parents=True)
        (base2 / "storage" / "memes" / "laugh" / "old.mp4").write_bytes(b"x")
        with mock.patch.object(M, "_app_base", return_value=base2), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CINEPULSE_MEMES", None)
            self.assertEqual(M.default_meme_dir(), base2 / "storage" / "memes")


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class CombinedMatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.custom = cls.tmp / "user_memes"
        (cls.custom / "laugh").mkdir(parents=True)
        shutil.copy(PACK / "laugh" / "laugh_01_lol.gif", cls.custom / "laugh" / "my_own_lol.gif")  # a user GIF
        cls.base = cls.tmp / "base.mp4"
        flat_video(cls.base)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def settings(self, source, **kw):
        return {"enabled": True, "source": source, "library_dir": str(self.custom), "builtin_dir": str(PACK), "mode": "overlay",
                "min_score": 0.2, "max_per_minute": 20, **kw}

    SEGS = [{"start": 0.5, "end": 3.0, "text": "LOL that was hilarious!!"}, {"start": 4.0, "end": 7.0, "text": "OMG no way, unbelievable!"}]

    def test_each_source_searches_only_its_own_library(self):
        built = M.plan_for_video(self.SEGS, self.settings("builtin"), (360, 640), 8.0, record=False)
        mine = M.plan_for_video(self.SEGS, self.settings("custom"), (360, 640), 8.0, record=False)
        both = M.plan_for_video(self.SEGS, self.settings("both"), (360, 640), 8.0, record=False)
        self.assertEqual(built["library"]["clips"], len(json.loads((PACK / "manifest.json").read_text())["files"]))
        self.assertEqual({m["source"] for m in built["matches"]}, {"builtin"})
        self.assertEqual(len(built["matches"]), 2)
        self.assertEqual([m["emotion"] for m in built["matches"]], ["laugh", "shock"])
        self.assertEqual([m["source"] for m in mine["matches"]], ["custom"])   # only the laugh GIF exists there
        self.assertEqual(mine["matches"][0]["meme_name"], "my_own_lol.gif")
        self.assertEqual(both["library"]["clips"], built["library"]["clips"] + 1)
        self.assertEqual(len(both["matches"]), 2)

    def test_combined_ids_are_unique_and_your_own_clip_wins_a_tie(self):
        lib = M.CombinedLibrary(M.MemeLibrary(str(self.custom)), M.BuiltinLibrary(str(PACK))).scan()
        rels = [c["rel"] for c in lib.clips]
        self.assertEqual(len(rels), len(set(rels)))
        self.assertTrue(all(r.startswith(("my/", "stock/")) for r in rels))
        plan = M.plan_memes([self.SEGS[0]], lib, M.MemeSettings(enabled=True, mode="overlay", min_score=0.2, max_per_minute=20), 8.0)
        self.assertEqual(plan["matches"][0]["source"], "custom")  # identical GIF in both: the user's own is picked
        s = lib.summary()
        self.assertEqual((s["custom"], s["builtin"]), (1, len(lib.clips) - 1))

    def test_usage_is_remembered_in_the_custom_folder_and_never_in_the_builtin_one(self):
        before = {p.name for p in PACK.iterdir()}
        M.plan_for_video(self.SEGS, self.settings("builtin"), (360, 640), 8.0, record=True)
        M.plan_for_video(self.SEGS, self.settings("both"), (360, 640), 8.0, record=True)
        self.assertEqual({p.name for p in PACK.iterdir()}, before, "the shipped pack is never written to")
        use = json.loads((self.custom / ".meme_usage.json").read_text())
        self.assertTrue(use and all(k.startswith(("my/", "stock/")) for k in use))

    def test_default_source_still_uses_only_the_custom_folder(self):
        cfg = {"enabled": True, "library_dir": str(self.custom), "mode": "overlay", "min_score": 0.2, "max_per_minute": 20}
        plan = M.plan_for_video(self.SEGS, cfg, (360, 640), 8.0, record=False)
        self.assertEqual(plan["library"]["clips"], 1)
        self.assertEqual(plan["library"]["source"], "custom")

    def test_missing_builtin_pack_degrades_with_a_warning_when_alone_and_is_ignored_when_combined(self):
        empty = self.tmp / "nopack"
        empty.mkdir(exist_ok=True)
        alone = M.plan_for_video(self.SEGS, self.settings("builtin", builtin_dir=str(empty)), (360, 640), 8.0, record=False)
        self.assertEqual(alone["matches"], [])
        self.assertTrue(alone["warnings"])
        both = M.plan_for_video(self.SEGS, self.settings("both", builtin_dir=str(empty)), (360, 640), 8.0, record=False)
        self.assertEqual(len(both["matches"]), 1)

    def test_gif_loops_to_fill_its_slot_and_is_spliced_with_ffmpeg(self):
        plan = M.plan_for_video(self.SEGS[:1], self.settings("builtin", mode="cutaway"), (360, 640), 8.0, record=False)
        m = plan["matches"][0]
        self.assertTrue(m["loops"])
        self.assertGreaterEqual(m["duration"], 2.4)  # the 1.8 s GIF repeats to fill >= 2.5 s
        out = self.tmp / "gif_out.mp4"
        r = ve.splice_memes(str(self.base), str(out), plan["matches"])
        self.assertEqual(r["memes_applied"], 1)
        flat = mean_luma(out, 0.1)
        self.assertGreater(abs(mean_luma(out, m["start"] + 0.5) - flat), 20)   # the GIF is on screen...
        self.assertGreater(abs(mean_luma(out, m["end"] - 0.35) - flat), 20)    # ...still, after its first 1.8 s loop ended
        self.assertLess(abs(mean_luma(out, m["end"] + 1.0) - flat), 6)          # and gone afterwards
        self.assertEqual(ve._probe_media("ffmpeg", str(out))["width"], 360)     # picture size untouched

    def test_still_picture_is_held_and_overlaid(self):
        out = self.tmp / "png_out.mp4"
        item = {"meme_path": str(PACK / "cool" / "cool_04_deal-with-it.png"), "start": 1.0, "end": 3.5, "mode": "overlay",
                "rect": (40, 40, 160, 160), "use_audio": False}
        self.assertEqual(ve.splice_memes(str(self.base), str(out), [item])["memes_applied"], 1)
        self.assertGreater(abs(mean_luma(out, 3.2) - mean_luma(out, 0.2)), 8)

    def test_gif_and_image_input_arguments(self):
        self.assertEqual(ve._meme_input_args("a.GIF", 0.0, 2.0), ["-ignore_loop", "0", "-t", "2.000", "-i", "a.GIF"])
        self.assertEqual(ve._meme_input_args("a.png", 0.0, 2.0)[:2], ["-loop", "1"])
        self.assertEqual(ve._meme_input_args("a.mp4", 1.5, 2.0), ["-ss", "1.500", "-t", "2.000", "-i", "a.mp4"])  # videos unchanged


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class CustomUploadTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.lib = M.MemeLibrary(str(self.d / "user_memes"))

    def test_gif_png_and_mp4_can_be_added(self):
        gif = (PACK / "shock" / "shock_01_omg.gif").read_bytes()
        png = (PACK / "cool" / "cool_04_deal-with-it.png").read_bytes()
        a = self.lib.add_file("My Shock.gif", gif, "shock")
        b = self.lib.add_file("deal.PNG", png, "cool")
        self.assertEqual((a["kind"], b["kind"]), ("gif", "image"))
        self.assertTrue(a["loops"] and b["loops"])
        self.assertEqual(b["duration"], M.IMAGE_SECONDS)
        self.assertFalse(b["has_audio"])
        self.assertIn("shock", a["emotions"])
        self.assertEqual(self.lib.summary()["clips"], 2)

    def test_unsupported_and_corrupt_files_are_refused(self):
        for name, data in (("x.exe", b"MZ"), ("x.txt", b"hi"), ("empty.gif", b""), ("fake.png", b"not an image")):
            with self.assertRaises(ValueError):
                self.lib.add_file(name, data)
        self.assertEqual(self.lib.summary()["clips"], 0)

    def test_path_tricks_in_uploaded_names_stay_inside_the_library(self):
        gif = (PACK / "shock" / "shock_01_omg.gif").read_bytes()
        clip = self.lib.add_file("../../evil.gif", gif)
        self.assertEqual(Path(clip["path"]).parent, (self.d / "user_memes"))
        self.assertFalse((self.d / "evil.gif").exists())


@unittest.skipUnless(HAVE_FFMPEG, "needs ffmpeg")
class PackBuilderTests(unittest.TestCase):
    def test_builder_writes_a_valid_pack_and_is_idempotent(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        first = builtin_pack.build_builtin_pack(str(d))
        self.assertEqual(first["created"], first["total"])
        second = builtin_pack.build_builtin_pack(str(d))
        self.assertEqual(second["created"], 0)
        lib = M.BuiltinLibrary(str(d)).scan()
        self.assertEqual((len(lib.clips), lib.failed), (first["total"], []))
        self.assertTrue((d / "README.txt").is_file())


if __name__ == "__main__":
    unittest.main()
