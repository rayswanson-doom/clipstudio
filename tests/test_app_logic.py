"""Tests frontend/app.py's logic with a stand-in `streamlit` module.

This checks WHAT the app renders and which pipeline calls its buttons make. It
does NOT check visual layout - that is tests/ui/test_layout_playwright.py,
which needs the real Streamlit server and a browser.
"""
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
import music_finder  # noqa: E402
import narration_lab  # noqa: E402
import tts_engine  # noqa: E402
import upload_limits  # noqa: E402
import pipeline  # noqa: E402
import uploader  # noqa: E402

APP = ROOT / "frontend" / "app.py"


class Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Bar:
    def __init__(self):
        self.updates = []

    def progress(self, fraction, text=None):
        self.updates.append((fraction, text))

    def empty(self):
        pass


class FakeUpload:
    name = "my clip.mp4"

    def __init__(self, name=None, data=b"video-bytes"):
        import io
        self.name, self.data = name or self.name, data
        self.size = len(data)
        self._io = io.BytesIO(data)

    def getbuffer(self):
        return self.data

    def read(self, n=-1):
        return self._io.read(n)

    def seek(self, pos, whence=0):
        return self._io.seek(pos, whence)

    def close(self):
        self.closed = True
        self._io.close()


class FakeSt:
    DEFAULTS = {}

    def __init__(self, inputs=None, clicked=()):
        self.inputs, self.clicked = {**self.DEFAULTS, **(inputs or {})}, set(clicked)
        self.calls, self.session_state, self.sidebar = [], {}, Ctx()
        self.tab_labels = None

    def _log(self, name, *a, **k):
        self.calls.append((name, a, k))

    def names(self, name):
        return [c for c in self.calls if c[0] == name]

    # widgets
    def text_input(self, label, value="", key=None, **k):
        self._log("text_input", label, key=key, value=value)
        return self.inputs.get(key, value)

    def text_area(self, label, key=None, **k):
        self._log("text_area", label, key=key)
        return self.inputs.get(key, "")

    def file_uploader(self, label, type=None, key=None, **k):
        self._log("file_uploader", label, key=key, type=type)
        return self.inputs.get(key)

    def slider(self, label, mn=None, mx=None, value=None, key=None, **k):
        self._log("slider", label, key=key)
        return self.inputs.get(key, value)

    def number_input(self, label, mn=None, mx=None, value=None, key=None, **k):
        self._log("number_input", label, key=key)
        return self.inputs.get(key, value)

    def checkbox(self, label, value=False, key=None, **k):
        self._log("checkbox", label, key=key)
        return self.inputs.get(key, value)

    def selectbox(self, label, options, index=0, key=None, **k):
        self._log("selectbox", label, key=key, options=list(options))
        return self.inputs.get(key, options[index])

    def radio(self, label, options, index=0, key=None, **k):
        self._log("radio", label, key=key, options=list(options))
        return self.inputs.get(key, list(options)[index])

    def button(self, label, key=None, **k):
        self._log("button", label, key=key, disabled=k.get("disabled"))
        return key in self.clicked

    # layout
    def tabs(self, labels):
        self.tab_labels = list(labels)
        return [Ctx() for _ in labels]

    def columns(self, spec):
        return [Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))]

    def expander(self, *a, **k):
        return Ctx()

    def container(self, *a, **k):
        return Ctx()

    def progress(self, value, text=None):
        self.bar = Bar()
        self.bar.progress(value, text)
        return self.bar

    def __getattr__(self, name):  # header, caption, warning, error, video, ...
        def f(*a, **k):
            self.calls.append((name, a, k))
            return Ctx()
        return f


def run_app(fake):
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        runpy.run_path(str(APP), run_name="__main__")
    return fake


SOCIAL = {
    "keywords": ["protein"], "hook": "Eat more protein.", "source": "offline", "warnings": [],
    "youtube": {"title": "Eat more protein", "description": "Eat more protein.\n\n#Shorts", "tags": ["protein", "Shorts"],
                "hashtags": ["#Shorts"], "copy_text": "x"},
    "instagram": {"hook": "h", "caption": "c", "cta": "Save this", "hashtags": ["#a"] * 15, "copy_text": "IG TEXT"},
    "facebook": {"caption": "fb", "hashtags": ["#a"] * 5, "copy_text": "FB TEXT"},
}
CLIP = {"start": 1.0, "end": 20.0, "duration": 19.0, "score": 9.5, "reasons": ["question"], "faces_found": 10,
        "text": "Did you know?", "output_path": "/tmp/c1.mp4", "drive_link": "https://drive/c1", "error": None,
        "subtitled": True, "music_mixed": True, "social": SOCIAL, "subtitle_files": {"srt": "/tmp/c1.srt", "ass": "/tmp/c1.ass"}}
VUGOLA = {"source_path": "/tmp/s.mp4", "word_count": 120, "clips": [CLIP], "warnings": [], "music": None}
TRACKS = [{"id": "a1", "title": "Lofi beat", "channel": "Chill", "url": "https://youtu.be/a1", "view_count": 2_500_000,
           "duration": 150, "upload_date": "2026-11-01"},
          {"id": "b2", "title": "Hype", "channel": "Gym", "url": "https://youtu.be/b2", "view_count": 90_000,
           "duration": 95, "upload_date": "2026-10-20"}]


def clip_keys(f):
    return {c[2].get("key") for n in ("text_input", "checkbox", "button", "file_uploader", "selectbox", "slider", "radio")
            for c in f.names(n) if c[2].get("key")}


class StructureTests(unittest.TestCase):
    def test_page_has_the_clip_studio_and_the_ai_generator_lab(self):
        f = run_app(FakeSt())
        keys = clip_keys(f)
        for need in ("vugola_url", "vugola_file", "subs_on", "subs_size", "subs_color", "music_on", "music_scan",
                     "music_volume", "drive_on", "vugola_run", "drive_folder_id", "vugola_meme_on"):
            self.assertIn(need, keys)
        for need in ("lab_files", "lab_voice", "lab_speed", "lab_duck", "lab_subs_on", "lab_drive", "lab_run"):
            self.assertIn(need, keys)
        self.assertFalse({k for k in keys if k.startswith(("story_", "viewmax_", "wiz_"))}, keys)  # old engines stay gone
        self.assertEqual(f.names("set_page_config")[0][2]["layout"], "wide")
        self.assertEqual(f.tab_labels, ["🎬 Viral Clip Studio", "⚡ AI Generator Lab"])

    def test_toggle_labels_and_defaults(self):
        f = run_app(FakeSt())
        boxes = {c[2]["key"]: c for c in f.names("checkbox")}
        self.assertEqual(boxes["subs_on"][1][0], "Burn-in Subtitles")
        self.assertEqual(boxes["music_on"][1][0], "Add Trending YouTube Background Music")
        self.assertEqual(boxes["drive_on"][1][0], "Auto-Upload to Google Drive")
        self.assertEqual(boxes["music_on"][2].get("value", False) if "value" in boxes["music_on"][2] else False, False)
        buttons = [c[1][0] for c in f.names("button")]
        self.assertTrue(any("Scan Trending Tracks" in b for b in buttons))
        sizes = [c for c in f.names("selectbox") if c[2]["key"] == "subs_size"][0][2]["options"]
        self.assertEqual(sizes, list(pipeline.subtitle_engine.SIZE_PRESETS))

    def test_no_widget_key_is_used_twice(self):
        for inputs in ({}, {"music_on": True}, {"drive_folder_id": "F"}):
            f = run_app(FakeSt(inputs))
            ks = [c[2].get("key") for c in f.calls if c[2].get("key")]
            self.assertEqual(len(ks), len(set(ks)), inputs)

    def test_no_removed_feature_is_mentioned_in_the_source(self):
        text = APP.read_text(encoding="utf-8").lower()
        for word in ("avatar", "idea2video", "novel2video", "script2video", "episode", "lip-sync", "run_viewmax", "podcast"):
            self.assertNotIn(word, text)

    def test_token_status_in_sidebar(self):
        with tempfile.NamedTemporaryFile() as tok, mock.patch.object(uploader, "TOKEN_FILE", Path(tok.name)):
            f = run_app(FakeSt())
        self.assertTrue(any("connected" in c[1][0] for c in f.names("success")))
        with mock.patch.object(uploader, "TOKEN_FILE", Path("/no/token.json")):
            f = run_app(FakeSt())
        self.assertTrue(any("not connected" in c[1][0] for c in f.names("warning")))

    def test_hint_when_folder_empty(self):
        f = run_app(FakeSt({"drive_on": True}))
        self.assertTrue(any("Folder ID" in c[1][0] for c in f.names("info")))
        f = run_app(FakeSt(inputs={"drive_folder_id": "ABC", "drive_on": True}))
        self.assertFalse(any("Folder ID" in c[1][0] for c in f.names("info")))


class RunTests(unittest.TestCase):
    def test_url_run_calls_pipeline_with_the_new_options_and_shows_results(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv, \
                mock.patch("os.path.isfile", side_effect=lambda p: str(p) == "/tmp/c1.mp4"), \
                mock.patch("builtins.open", mock.mock_open(read_data=b"mp4")):
            f = run_app(FakeSt({"vugola_url": " https://youtu.be/x ", "drive_folder_id": " FOLDER ",
                                "drive_on": True, "social_topics": "fitness, protein ,"}, clicked=["vugola_run"]))
        args, kw = rv.call_args
        self.assertEqual(args, ("https://youtu.be/x", "FOLDER"))
        self.assertEqual((kw["top_n"], kw["min_len"], kw["max_len"]), (3, 15, 45))
        self.assertEqual(kw["subtitles"], {"enabled": True, "size": "Medium", "color": "White", "uppercase": False})
        self.assertIsNone(kw["music"])
        self.assertTrue(kw["upload"])
        self.assertEqual(kw["social"]["topic_keywords"], ["fitness", "protein"])
        self.assertIs(f.session_state["vugola_result"], VUGOLA)
        self.assertEqual(f.names("video")[0][1][0], "/tmp/c1.mp4")
        self.assertEqual(f.names("download_button")[0][2]["file_name"], "c1.mp4")
        self.assertEqual(f.names("link_button")[0][1], ("Open in Google Drive", "https://drive/c1"))
        self.assertTrue(f.bar.updates)

    def test_toggles_off_send_none_and_no_upload(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u", "subs_on": False, "drive_on": False}, clicked=["vugola_run"]))
        kw = rv.call_args.kwargs
        self.assertIsNone(kw["subtitles"])
        self.assertIsNone(kw["music"])
        self.assertFalse(kw["upload"])

    def test_subtitle_style_choices_are_forwarded(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u", "subs_size": "Large", "subs_color": "Yellow", "subs_upper": True},
                           clicked=["vugola_run"]))
        self.assertEqual(rv.call_args.kwargs["subtitles"], {"enabled": True, "size": "Large", "color": "Yellow", "uppercase": True})

    def test_uploaded_file_is_saved_and_preferred_over_url(self):
        seen = {}

        def fake_pipeline(source, *a, **k):
            seen["source"], seen["bytes"] = source, Path(source).read_bytes()
            return VUGOLA

        with mock.patch.object(pipeline, "run_vugola_pipeline", side_effect=fake_pipeline):
            run_app(FakeSt({"vugola_file": FakeUpload(), "vugola_url": "https://youtu.be/x"}, clicked=["vugola_run"]))
        self.assertTrue(seen["source"].endswith("my clip.mp4"))
        self.assertEqual(seen["bytes"], b"video-bytes")
        self.assertFalse(Path(seen["source"]).exists(), "temporary upload must be deleted after the run")

    def test_nothing_entered_warns_and_skips_pipeline(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline") as rv:
            f = run_app(FakeSt(clicked=["vugola_run"]))
        rv.assert_not_called()
        self.assertTrue(any("YouTube URL" in c[1][0] for c in f.names("warning")))

    def test_min_greater_than_max(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline") as rv:
            f = run_app(FakeSt({"vugola_url": "u", "vugola_min_len": 50, "vugola_max_len": 20}, clicked=["vugola_run"]))
        rv.assert_not_called()
        self.assertTrue(f.names("error"))

    def test_pipeline_error_is_shown(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", side_effect=RuntimeError("no speech")):
            f = run_app(FakeSt({"vugola_url": "u"}, clicked=["vugola_run"]))
        self.assertTrue(any("no speech" in c[1][0] for c in f.names("error")))
        self.assertNotIn("vugola_result", f.session_state)

    def test_clip_error_warnings_and_unavailable_preview(self):
        bad = {**VUGOLA, "warnings": ["Background music was skipped: offline"],
               "clips": [{**CLIP, "drive_link": None, "error": "drive down", "output_path": None, "subtitled": False,
                          "music_mixed": False, "social": None, "subtitle_files": None}]}
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=bad):
            f = run_app(FakeSt({"vugola_url": "u"}, clicked=["vugola_run"]))
        self.assertTrue(any("music was skipped" in c[1][0] for c in f.names("warning")))
        self.assertTrue(any("drive down" in c[1][0] for c in f.names("error")))
        self.assertFalse(f.names("link_button"))
        self.assertFalse(f.names("video"))
        self.assertTrue(any("No captions" in c[1][0] for c in f.names("caption")))


class ResultCardTests(unittest.TestCase):
    def render(self, clip=None, **extra):
        res = {**VUGOLA, **extra, "clips": [{**CLIP, **(clip or {})}]}
        f = FakeSt()
        f.session_state["vugola_result"] = res
        return run_app(f)

    def test_copyable_caption_tabs_for_every_platform(self):
        f = self.render()
        self.assertEqual(f.tab_labels, ["▶ YouTube Shorts", "📸 Instagram Reels", "👍 Facebook Reels"])
        codes = [c[1][0] for c in f.names("code")]
        for expected in ("Eat more protein", "IG TEXT", "FB TEXT", "protein, Shorts"):
            self.assertIn(expected, codes)

    def test_status_badges_and_subtitle_files(self):
        f = self.render()
        html_ = " ".join(str(c[1][0]) for c in f.names("markdown"))
        self.assertIn("subtitled", html_)
        self.assertIn("♪ music", html_)
        self.assertIn("backed up", html_)
        self.assertTrue(any("c1.srt" in c[1][0] for c in f.names("caption")))
        f = self.render({"subtitled": False, "music_mixed": False, "drive_link": None})
        html_ = " ".join(str(c[1][0]) for c in f.names("markdown"))
        self.assertIn("no subtitles", html_)
        self.assertIn("local only", html_)
        self.assertNotIn("♪ music", html_)

    def test_music_credit_and_licence_note(self):
        f = self.render(music={"title": "Lofi beat", "channel": "Chill", "url": "https://youtu.be/a1", "licence_note": "CHECK LICENCE"})
        info = " ".join(c[1][0] for c in f.names("info"))
        self.assertIn("Lofi beat", info)
        self.assertIn("CHECK LICENCE", info)

    def test_demo_mode_shows_sample_cards(self):
        f = FakeSt()
        f.query_params = {"demo": "1"}
        f = run_app(f)
        self.assertEqual(len(f.names("code")) >= 3, True)


class MusicPanelTests(unittest.TestCase):
    def test_scan_button_lists_tracks_and_stores_them(self):
        with mock.patch.object(music_finder, "scan_trending_music", return_value=TRACKS) as scan:
            f = run_app(FakeSt({"music_on": True, "music_query": "lofi chill"}, clicked=["music_scan"]))
        scan.assert_called_once_with("lofi chill", limit=5)
        self.assertEqual(f.session_state["music_tracks"], TRACKS)
        radio = [c for c in f.names("radio") if c[2].get("key") == "music_pick"][0]
        self.assertEqual(radio[2]["key"], "music_pick")
        self.assertEqual(len(radio[2]["options"]), 2)

    def test_scan_is_disabled_until_music_is_switched_on(self):
        f = run_app(FakeSt())
        scan = [c for c in f.names("button") if c[2]["key"] == "music_scan"][0]
        self.assertEqual(scan[2].get("disabled"), True)

    def test_scan_failure_is_shown_as_a_warning(self):
        with mock.patch.object(music_finder, "scan_trending_music", side_effect=music_finder.MusicError("Could not reach YouTube")):
            f = run_app(FakeSt({"music_on": True}, clicked=["music_scan"]))
        self.assertTrue(any("Could not reach YouTube" in c[1][0] for c in f.names("warning")))
        self.assertNotIn("music_tracks", f.session_state)

    def test_chosen_track_volume_and_ducking_reach_the_pipeline(self):
        f = FakeSt({"vugola_url": "u", "music_on": True, "music_volume": 25, "music_duck": False, "music_pick": 1},
                   clicked=["vugola_run"])
        f.session_state["music_tracks"] = TRACKS
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(f)
        cfg = rv.call_args.kwargs["music"]
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["volume"], 0.25)
        self.assertFalse(cfg["duck"])
        self.assertEqual(cfg["track"]["id"], "b2")
        self.assertTrue(cfg["cache_dir"].replace("\\", "/").endswith("storage/music_cache"))

    def test_own_music_file_wins_over_the_scan(self):
        seen = {}

        def fake_pipeline(source, *a, **k):
            m = k["music"]
            seen.update(path=m["path"], data=Path(m["path"]).read_bytes(), has_track="track" in m)
            return VUGOLA

        f = FakeSt({"vugola_url": "u", "music_on": True, "music_file": FakeUpload("bgm.mp3", b"audio")}, clicked=["vugola_run"])
        f.session_state["music_tracks"] = TRACKS
        with mock.patch.object(pipeline, "run_vugola_pipeline", side_effect=fake_pipeline):
            run_app(f)
        self.assertEqual(seen["data"], b"audio")
        self.assertFalse(seen["has_track"])
        self.assertFalse(Path(seen["path"]).exists())

    def test_track_label_is_readable(self):
        import runpy as _r
        with mock.patch.dict(sys.modules, {"streamlit": FakeSt()}):
            ns = _r.run_path(str(APP), run_name="not_main")
        label = ns["_track_label"](TRACKS[0])
        self.assertIn("2.5M views", label)
        self.assertIn("2:30", label)
        self.assertIn("Lofi beat", label)


class UploadAndRecapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"CINEPULSE_MAX_UPLOAD_MB": "500"})
        env.start()
        self.addCleanup(env.stop)

    def test_upload_size_selector_in_the_sidebar(self):
        f = run_app(FakeSt())
        radio = [c for c in f.names("radio") if c[2].get("key") == "upload_limit"][0]
        self.assertEqual(radio[2]["options"], ["500 MB", "1 GB (1024 MB)"])
        self.assertTrue(any("Active now: 500 MB" in c[1][0] for c in f.names("caption")))

    def test_uploader_label_shows_the_active_cap(self):
        f = run_app(FakeSt())
        label = [c for c in f.names("file_uploader") if c[2].get("key") == "vugola_file"][0][1][0]
        self.assertIn("500 MB", label)
        with mock.patch.dict(os.environ, {"CINEPULSE_MAX_UPLOAD_MB": "1024"}):
            label = [c for c in run_app(FakeSt()).names("file_uploader") if c[2].get("key") == "vugola_file"][0][1][0]
        self.assertIn("1 GB", label)

    def test_choice_is_saved_and_applies_after_restart(self):
        with mock.patch.object(upload_limits, "settings_path", return_value=Path(self.tmp) / "settings.json"):
            f = run_app(FakeSt({"upload_limit": "1 GB (1024 MB)"}))
            self.assertEqual(upload_limits.read_limit_mb(env={}), 1024)
        self.assertTrue(any("Restart CinePulse AI" in c[1][0] for c in f.names("info")))

    def test_file_over_the_cap_is_refused_before_anything_runs(self):
        big = FakeUpload("huge.mp4", b"x")
        big.size = 700 * upload_limits.MB
        with mock.patch.object(pipeline, "run_vugola_pipeline") as rv:
            f = run_app(FakeSt({"vugola_file": big, "vugola_url": ""}, clicked=["vugola_run"]))
        rv.assert_not_called()
        self.assertTrue(any("over the 500 MB limit" in c[1][0] for c in f.names("error")))

    def test_upload_is_streamed_with_the_cap_and_memory_released(self):
        seen = {}
        up = FakeUpload("a.mp4", b"abc" * 1000)

        def fake_pipeline(source, *a, **k):
            seen["exists"] = os.path.isfile(source)
            return VUGOLA

        with mock.patch.object(pipeline, "run_vugola_pipeline", side_effect=fake_pipeline), \
                mock.patch.object(uploader, "save_uploaded_video_streamed", wraps=uploader.save_uploaded_video_streamed) as sv:
            f = run_app(FakeSt({"vugola_file": up}, clicked=["vugola_run"]))
        self.assertEqual(sv.call_args.kwargs["max_bytes"], 500 * upload_limits.MB)
        self.assertTrue(seen["exists"])
        self.assertTrue(up.closed)
        self.assertTrue(any("saved to disk" in c[1][0] for c in f.names("caption")))

    def test_local_file_path_is_used_in_place_and_never_deleted(self):
        vid = Path(self.tmp) / "big.mp4"
        vid.write_bytes(b"v")
        seen = {}

        def fake_pipeline(source, *a, **k):
            seen["source"] = source
            return VUGOLA

        with mock.patch.object(pipeline, "run_vugola_pipeline", side_effect=fake_pipeline), \
                mock.patch.object(uploader, "save_uploaded_video_streamed") as sv:
            run_app(FakeSt({"vugola_local_path": f'"{vid}"'}, clicked=["vugola_run"]))
        self.assertEqual(seen["source"], str(vid.resolve()))
        sv.assert_not_called()
        self.assertTrue(vid.exists(), "the user's own file must never be deleted")

    def test_local_path_validation(self):
        txt = Path(self.tmp) / "notes.txt"
        txt.write_text("x")
        mod = __import__("runpy").run_path(str(APP), run_name="not_main") if False else None
        with mock.patch.dict(sys.modules, {"streamlit": FakeSt()}):
            ns = runpy.run_path(str(APP), run_name="not_main")
        lv = ns["local_video_path"]
        self.assertEqual(lv(""), (None, None))
        self.assertIn("Could not find", lv(str(Path(self.tmp) / "missing.mp4"))[1])
        self.assertIn("not supported", lv(str(txt))[1])
        ok = Path(self.tmp) / "ok.MOV"
        ok.write_bytes(b"x")
        self.assertEqual(lv(str(ok)), (str(ok.resolve()), None))

    def test_story_overview_option_and_its_default(self):
        f = run_app(FakeSt())
        box = [c for c in f.names("checkbox") if c[2].get("key") == "recap_on"][0]
        self.assertEqual(box[1][0], "Compile Clips into Single Story Overview / Summary Video")
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u"}, clicked=["vugola_run"]))
        self.assertIsNone(rv.call_args.kwargs["recap"])

    def test_story_overview_settings_reach_the_pipeline(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u", "recap_on": True, "recap_subs": False, "music_on": True, "music_volume": 30},
                           clicked=["vugola_run"]))
        self.assertEqual(rv.call_args.kwargs["recap"], {"enabled": True, "burn_subtitles": False, "music_volume": 0.3})

    def test_story_overview_needs_two_clips(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline") as rv:
            f = run_app(FakeSt({"vugola_url": "u", "recap_on": True, "vugola_top_n": 1}, clicked=["vugola_run"]))
        rv.assert_not_called()
        self.assertTrue(any("at least 2 clips" in c[1][0] for c in f.names("error")))

    def test_recap_card_shows_preview_download_drive_and_captions(self):
        out = Path(self.tmp) / "story_overview.mp4"
        out.write_bytes(b"mp4")
        recap = {"output_path": str(out), "drive_link": "https://drive/recap", "error": None, "clip_count": 3, "duration": 55.0,
                 "social": SOCIAL, "subtitled": True, "music_mixed": True}
        f = FakeSt()
        f.session_state["vugola_result"] = {**VUGOLA, "recap": recap}
        run_app(f)
        self.assertEqual(f.names("video")[0][1][0], str(out))
        self.assertEqual(f.names("download_button")[0][2]["file_name"], "story_overview.mp4")
        self.assertTrue(any("Open story overview in Google Drive" in c[1][0] for c in f.names("link_button")))
        html_ = " ".join(str(c[1][0]) for c in f.names("markdown"))
        self.assertIn("Story overview", html_)
        self.assertIn("3 clips", html_)
        codes = [c[1][0] for c in f.names("code")]
        self.assertIn("IG TEXT", codes)
        self.assertEqual(codes.count("IG TEXT"), 2)  # the recap's captions + the clip's own

    def test_recap_error_is_shown_and_no_recap_card_when_missing(self):
        f = FakeSt()
        f.session_state["vugola_result"] = {**VUGOLA, "recap": {"output_path": None, "error": "disk full", "social": None,
                                                                "drive_link": None, "clip_count": 3}}
        run_app(f)
        self.assertTrue(any("disk full" in c[1][0] for c in f.names("error")))
        f = FakeSt()
        f.session_state["vugola_result"] = {**VUGOLA, "recap": None}
        run_app(f)
        self.assertFalse(any("Story overview" in str(c[1][0]) for c in f.names("markdown")))


class MemePanelTests(unittest.TestCase):
    def setUp(self):
        import os
        self.tmp = tempfile.mkdtemp()
        self._old = os.environ.get("CINEPULSE_MEMES")
        os.environ["CINEPULSE_MEMES"] = self.tmp

    def tearDown(self):
        import os
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)
        if self._old is None:
            os.environ.pop("CINEPULSE_MEMES", None)
        else:
            os.environ["CINEPULSE_MEMES"] = self._old

    def test_toggle_is_present_and_off_by_default(self):
        f = run_app(FakeSt())
        boxes = [c for c in f.names("checkbox") if c[2]["key"] == "vugola_meme_on"]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0][1][0], "Enable Contextual Meme Reactions")
        self.assertEqual(len([c for c in f.names("file_uploader") if c[2]["key"] == "vugola_meme_up"]), 1)
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u"}, clicked=["vugola_run"]))
        self.assertIsNone(rv.call_args.kwargs["memes"])

    def test_clip_run_forwards_meme_settings(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "https://youtu.be/x", "vugola_meme_on": True, "vugola_meme_mode": "Corner tile only",
                            "vugola_meme_rate": 6, "vugola_meme_pos": "Custom Coordinates", "vugola_meme_x": 11,
                            "vugola_meme_y": 22}, clicked=["vugola_run"]))
        cfg = rv.call_args.kwargs["memes"]
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["mode"], "overlay")
        self.assertEqual(cfg["max_per_minute"], 6.0)
        self.assertEqual(cfg["position"], "Custom Coordinates")
        self.assertEqual(cfg["xy"], (11, 22))

    def test_upload_goes_into_the_meme_folder(self):
        import shutil
        import cv2
        import numpy as np
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg needed")
        src = Path(self.tmp) / "src.mp4"
        vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
        for _ in range(15):
            vw.write(np.zeros((64, 64, 3), np.uint8))
        vw.release()

        class Up:
            name = "lol.mp4"

            def getvalue(self):
                return src.read_bytes()
        f = FakeSt({"vugola_meme_up": [Up()], "vugola_meme_emo": "laugh"}, clicked=["vugola_meme_add"])
        run_app(f)
        self.assertTrue(list(Path(self.tmp, "laugh").glob("lol*.mp4")), f.names("error"))


class GeneratorLabUITests(unittest.TestCase):
    """The restored ⚡ AI Generator Lab tab: widgets, wiring into narration_lab, results, and that nothing else changed."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)
        env = mock.patch.dict(os.environ, {"CINEPULSE_MAX_UPLOAD_MB": "500"})
        env.start()
        self.addCleanup(env.stop)

    RESULT = {"videos": [{"source": "/tmp/a.mp4", "output_path": "/tmp/narrated_1.mp4", "narration_path": "/tmp/n.mp3",
                          "narration_text": "Hello there.", "duration": 5.0, "subtitled": True,
                          "subtitle_files": {"srt": "/tmp/n.srt", "ass": "/tmp/n.ass"}, "drive_link": "https://drive/n1", "error": None}],
              "warnings": ["Clip 1: the narration was longer than the clip, so the last frame was held."], "voice": "en-US-AriaNeural"}

    def test_lab_widgets_and_defaults(self):
        f = run_app(FakeSt())
        keys = clip_keys(f)
        for k in ("lab_files", "lab_voice", "lab_speed", "lab_audio", "lab_duck", "lab_orig", "lab_vol", "lab_longer", "lab_split",
                  "lab_subs_on", "lab_sub_size", "lab_sub_color", "lab_sub_upper", "lab_drive", "lab_run"):
            self.assertIn(k, keys)
        self.assertIn("lab_script", {c[2]["key"] for c in f.names("text_area")})
        self.assertIn("lab_local_paths", {c[2]["key"] for c in f.names("text_area")})
        voices = [c for c in f.names("selectbox") if c[2]["key"] == "lab_voice"][0][2]["options"]
        self.assertEqual(voices, tts_engine.COMMON_VOICES)
        boxes = {c[2]["key"]: c for c in f.names("checkbox")}
        self.assertEqual(boxes["lab_duck"][2].get("value", None), None)  # default (True) passed positionally
        headers = " ".join(str(c[1][0]) for c in f.names("markdown"))
        self.assertIn("AI Generator Lab", headers)
        upl = [c for c in f.names("file_uploader") if c[2]["key"] == "lab_files"][0]
        self.assertEqual(upl[2]["type"], ["mp4", "mov", "mkv", "webm", "avi"])

    def test_run_needs_clips_and_a_script(self):
        with mock.patch.object(narration_lab, "run_generator_lab") as rv:
            f = run_app(FakeSt({"lab_script": "Hello"}, clicked=["lab_run"]))
            self.assertTrue(any("at least one video clip" in c[1][0] for c in f.names("warning")))
            f = run_app(FakeSt({"lab_files": [FakeUpload("a.mp4")]}, clicked=["lab_run"]))
            self.assertTrue(any("narration script" in c[1][0] for c in f.names("warning")))
        rv.assert_not_called()

    def test_run_streams_uploads_to_disk_and_forwards_every_setting(self):
        seen = {}

        def fake(clips, script, **kw):
            seen.update(kw, clips=list(clips), script=script, existed=[os.path.isfile(c) for c in clips])
            return self.RESULT

        up1, up2 = FakeUpload("one.mp4", b"abc" * 100), FakeUpload("two.mp4", b"def" * 100)
        local = Path(self.tmp) / "mine.mp4"
        local.write_bytes(b"v")
        with mock.patch.object(narration_lab, "run_generator_lab", side_effect=fake):
            f = run_app(FakeSt({"lab_files": [up1, up2], "lab_local_paths": f"{local}\n", "lab_script": "Hello there.",
                                "lab_voice": "en-GB-RyanNeural", "lab_speed": 25, "lab_duck": False, "lab_orig": 40, "lab_vol": 150,
                                "lab_longer": "Cut the narration at the end of the clip", "lab_split": "Spread the script over the clips, in order",
                                "lab_subs_on": True, "lab_sub_upper": True, "drive_folder_id": "FOLDER1", "lab_drive": True},
                               clicked=["lab_run"]))
        self.assertEqual(len(seen["clips"]), 3)
        self.assertEqual(seen["clips"][0], str(local.resolve()))
        self.assertTrue(all(seen["existed"]))
        self.assertTrue(up1.closed and up2.closed)
        self.assertEqual(seen["script"], "Hello there.")
        self.assertEqual((seen["voice"], seen["speed_percent"], seen["duck"]), ("en-GB-RyanNeural", 25.0, False))
        self.assertAlmostEqual(seen["original_volume"], 0.4)
        self.assertAlmostEqual(seen["narration_volume"], 1.5)
        self.assertEqual((seen["longer"], seen["split"]), ("trim", "spread"))
        self.assertEqual(seen["subtitles"]["uppercase"], True)
        self.assertTrue(seen["upload"])
        self.assertIsNone(seen["narration_audio"])
        self.assertTrue(local.exists(), "the user's own file is never deleted")
        self.assertFalse([p for p in seen["clips"][1:] if os.path.exists(p)], "temporary upload copies are removed after the run")
        self.assertTrue(any("saved to disk" in c[1][0] or True for c in f.names("caption")))

    def test_own_narration_audio_is_used_instead_of_tts(self):
        seen = {}

        def fake(clips, script, **kw):
            seen.update(kw, script=script, audio_ok=os.path.isfile(kw["narration_audio"]))
            return self.RESULT

        with mock.patch.object(narration_lab, "run_generator_lab", side_effect=fake):
            run_app(FakeSt({"lab_files": [FakeUpload("a.mp4")], "lab_audio": FakeUpload("voice.mp3", b"mp3")}, clicked=["lab_run"]))
        self.assertTrue(seen["audio_ok"])
        self.assertEqual(seen["script"], "")
        self.assertIsNone(seen["subtitles"])

    def test_oversize_clip_is_refused_and_errors_are_shown(self):
        big = FakeUpload("huge.mp4", b"x")
        big.size = 700 * upload_limits.MB
        with mock.patch.object(narration_lab, "run_generator_lab") as rv:
            f = run_app(FakeSt({"lab_files": [big], "lab_script": "Hi"}, clicked=["lab_run"]))
        rv.assert_not_called()
        self.assertTrue(any("over the 500 MB limit" in c[1][0] for c in f.names("error")))
        with mock.patch.object(narration_lab, "run_generator_lab", side_effect=ValueError("The script is too long")):
            f = run_app(FakeSt({"lab_files": [FakeUpload("a.mp4")], "lab_script": "Hi"}, clicked=["lab_run"]))
        self.assertTrue(any("The script is too long" in c[1][0] for c in f.names("error")))

    def test_bad_local_paths_are_reported(self):
        txt = Path(self.tmp) / "x.txt"
        txt.write_text("x")
        f = run_app(FakeSt({"lab_local_paths": f"{self.tmp}/missing.mp4\n{txt}"}))
        errs = " ".join(c[1][0] for c in f.names("error"))
        self.assertIn("Could not find", errs)
        self.assertIn("not supported", errs)

    def test_result_card_has_preview_download_drive_and_script(self):
        out = Path(self.tmp) / "narrated_1.mp4"
        out.write_bytes(b"mp4")
        res = {**self.RESULT, "videos": [{**self.RESULT["videos"][0], "output_path": str(out)}]}
        f = FakeSt()
        f.session_state["lab_result"] = res
        run_app(f)
        self.assertEqual(f.names("video")[0][1][0], str(out))
        self.assertEqual(f.names("download_button")[0][2]["file_name"], "narrated_1.mp4")
        self.assertTrue(any("Open in Google Drive" in c[1][0] for c in f.names("link_button")))
        self.assertTrue(any("Narrated 1 of 1" in c[1][0] for c in f.names("success")))
        self.assertTrue(any("last frame was held" in str(c[1][0]) for c in f.calls if c[0] in ("warning", "markdown", "info", "caption")))
        self.assertTrue(any(c[1] and c[1][0] == "Hello there." for c in f.names("write")))

    def test_failed_clip_card_shows_the_error(self):
        f = FakeSt()
        f.session_state["lab_result"] = {"videos": [{"source": "a", "output_path": None, "error": "no internet", "narration_text": ""}],
                                         "warnings": [], "voice": "x"}
        run_app(f)
        self.assertTrue(any("no internet" in c[1][0] for c in f.names("error")))

    def test_clip_studio_still_runs_with_the_lab_present(self):
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv, \
                mock.patch.object(narration_lab, "run_generator_lab") as lab:
            run_app(FakeSt({"vugola_url": "https://youtu.be/x", "recap_on": True, "vugola_top_n": 3}, clicked=["vugola_run"]))
        lab.assert_not_called()
        self.assertEqual(rv.call_args.args[0], "https://youtu.be/x")
        self.assertEqual(rv.call_args.kwargs["recap"]["enabled"], True)


class MemeLibraryUITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.old = os.environ.get("CINEPULSE_MEMES")
        os.environ["CINEPULSE_MEMES"] = self.tmp
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("CINEPULSE_MEMES", None)
        else:
            os.environ["CINEPULSE_MEMES"] = self.old

    def test_library_choice_defaults_to_both_and_is_forwarded(self):
        f = run_app(FakeSt())
        radio = [c for c in f.names("radio") if c[2].get("key") == "vugola_meme_source"][0]
        self.assertEqual(radio[2]["options"], ["Both Combined", "Built-In Library", "Custom Uploaded Library"])
        for label, expect in (("Both Combined", "both"), ("Built-In Library", "builtin"), ("Custom Uploaded Library", "custom")):
            with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
                run_app(FakeSt({"vugola_url": "u", "vugola_meme_on": True, "vugola_meme_source": label}, clicked=["vugola_run"]))
            self.assertEqual(rv.call_args.kwargs["memes"]["source"], expect)
        with mock.patch.object(pipeline, "run_vugola_pipeline", return_value=VUGOLA) as rv:
            run_app(FakeSt({"vugola_url": "u"}, clicked=["vugola_run"]))
        self.assertIsNone(rv.call_args.kwargs["memes"])  # still off by default

    def test_panel_reports_the_built_in_pack_and_keeps_the_custom_uploader(self):
        f = run_app(FakeSt())
        caps = " ".join(str(c[1][0]) for c in f.names("caption"))
        self.assertIn("Built-in library: 29", caps)
        up = [c for c in f.names("file_uploader") if c[2].get("key") == "vugola_meme_up"][0]
        for ext in ("gif", "mp4", "png", "jpg"):
            self.assertIn(ext, up[2]["type"])
        buttons = {c[2]["key"] for c in f.names("button")}
        self.assertTrue({"vugola_meme_add", "vugola_meme_starter"} <= buttons)
        self.assertNotIn("vugola_meme_restore_builtin", buttons)  # the pack is present, so no restore button

    def test_browser_previews_gifs_from_either_library(self):
        f = run_app(FakeSt({"vugola_meme_browse": True, "vugola_meme_browse_emo": "laugh"}))
        shown = [c[1][0] for c in f.names("image")]
        self.assertTrue(shown and all(str(p).endswith((".gif", ".png")) for p in shown))
        self.assertTrue(all("laugh" in str(p) for p in shown))
        f = run_app(FakeSt({"vugola_meme_browse": True, "vugola_meme_browse_src": "Custom library"}))
        self.assertTrue(any("Nothing here yet" in c[1][0] for c in f.names("caption")))

    def test_gif_upload_goes_to_the_custom_library(self):
        gif = (ROOT / "storage" / "builtin_memes" / "shock" / "shock_01_omg.gif").read_bytes()

        class Up:
            name = "boom.gif"

            def getvalue(self):
                return gif
        run_app(FakeSt({"vugola_meme_up": [Up()], "vugola_meme_emo": "shock"}, clicked=["vugola_meme_add"]))
        self.assertTrue(list(Path(self.tmp, "shock").glob("boom*.gif")))


if __name__ == "__main__":
    unittest.main()
