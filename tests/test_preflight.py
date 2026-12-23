import importlib.util
import io
import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from open_h3 import preflight, progress, weights

ROOT = Path(__file__).parents[1]


class Preflight(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        folders = SimpleNamespace(
            get_filename_list=lambda _: [],
            get_folder_paths=lambda category: [self.root / category],
            get_temp_directory=lambda: self.root,
        )
        self.mm = Mock(get_free_memory=Mock(return_value=64_000_000_000))
        video = SimpleNamespace(VideoFromFile=type("File", (), {}), VideoFromList=type("Joined", (), {}))
        modules = patch.dict(
            sys.modules,
            {
                "folder_paths": folders,
                "comfy": SimpleNamespace(model_management=self.mm),
                "comfy.model_management": self.mm,
                "comfy_api.latest": SimpleNamespace(InputImpl=video),
            },
        )
        self.video = video
        modules.start()
        self.addCleanup(modules.stop)
        self.frames = torch.zeros(1).expand(120, 576, 1024, 3)

    @patch.object(weights, "urlopen")
    def test_starter_uses_source_dimensions_and_stays_offline(self, network):
        report = preflight.render_report(self.frames, "3 steps", "768p", "nvfp4")
        self.assertIn("1344 x 756   120 frames at 24 fps   5.00 s", report)
        self.assertIn("1 x 124 internal frames", report)
        self.assertIn("0.00 GB on disk", report)
        self.assertIn(weights.ASSETS["fl2va"].name, report)
        self.assertNotIn(weights.ASSETS["ref2va"].name, report)
        self.assertFalse(list(self.root.iterdir()))
        network.assert_not_called()

    def test_resampled_length_and_ic_requirements(self):
        with patch.object(preflight, "clip_info", return_value=((1920, 1080), 140, 30, "yes")):
            with self.assertRaisesRegex(ValueError, "Got 112 frames.*113 frames"):
                preflight.render_report(None, "up3", "2K", "nvfp4")
        with patch.object(preflight, "clip_info", return_value=((1920, 1080), 150, 30, "yes")):
            report = preflight.render_report(None, "hf8", "2K", "int8", sharp=0, decoder="fast")
        self.assertIn("audio yes", report)
        self.assertIn("120 frames at 24 fps", report)
        self.assertIn("skip or repeat", report)
        for key in ("ref2va", "fast_vae", "int8"):
            self.assertIn(weights.ASSETS[key].name, report)
        for key in ("upscaler", "sharp", "nvfp4"):
            self.assertNotIn(weights.ASSETS[key].name, report)

    def test_window_and_motion_disk_estimates(self):
        with patch.object(weights, "disk_space", return_value=(1, 9_000_000_000)):
            clip = torch.zeros(1).expand(240, 576, 1024, 3)
            report = preflight.render_report(clip, "up3", "2K", "nvfp4", long_video="windows")
        self.assertIn("2 x 124 internal frames", report)
        self.assertIn("10.62 GB on disk", report)
        self.assertIn("Insufficient temporary space", report)
        report = preflight.render_report(self.frames, "up4", "2K", "nvfp4", motion_guidance=0.7)
        self.assertIn("5.49 GB on disk", report)

    def test_extreme_frame_rate_reports_passes_without_listing_them(self):
        # A 3 KB MP4 can declare one frame every 26 years.
        clip = ((64, 64), 1, Fraction(1, 819_208_192), "none")
        with (
            patch.object(preflight, "clip_info", return_value=clip),
            patch.object(preflight, "window_starts", create=True, side_effect=AssertionError),
        ):
            report = preflight.render_report(None, "3 steps", "768p", "nvfp4")
        self.assertIn("165218459 x 124 internal frames", report)
        self.assertIn("Insufficient temporary space", report)

    def test_source_memory_is_reported_for_files(self):
        minute = ((1920, 1080), 1800, 30, "yes")
        file, joined = self.video.VideoFromFile(), self.video.VideoFromList()
        file.get_stream_source = lambda: "clip.mp4"
        av = MagicMock()
        av.open.return_value.__enter__.return_value.format.name = "mov,mp4,m4a,3gp,3g2,mj2"
        for draft, free, expected, warning in (
            (file, 100, True, None),
            (file, 64, True, "try to read"),
            (joined, 64, True, None),
            (joined, 40, True, "single MP4"),
            (None, 1, False, None),
        ):
            self.mm.get_free_memory.return_value = free * 10**9
            with (
                self.subTest(draft=draft, free=free),
                patch.object(preflight, "clip_info", return_value=minute),
                patch.dict(sys.modules, {"av": av}),
            ):
                report = preflight.render_report(draft, "3 steps", "768p", "nvfp4")
                line = f"Source frames   44.79 GB in system RAM   {free}.00 GB free"
                self.assertEqual(line in report, expected)
                self.assertEqual(
                    [w for w in ("try to read", "single MP4") if w in report], [warning] * bool(warning)
                )

    def test_crop_warning_and_invalid_settings(self):
        report = preflight.render_report(self.frames, "3 steps", "768p", "nvfp4", framing="center crop")
        self.assertIn("1344 x 768", report)
        self.assertIn("Center crop removes edges", report)
        with self.assertRaisesRegex(ValueError, "start_sigma"):
            preflight.render_report(self.frames, "up4", "2K", "nvfp4", start_sigma=0.8)

    def test_minute_uses_windows_even_in_auto(self):
        clip = torch.zeros(1).expand(1440, 576, 1024, 3)
        report = preflight.render_report(clip, "3 steps", "2K", "nvfp4")
        self.assertIn("13 x 124 internal frames", report)
        self.assertIn("63.70 GB on disk", report)
        self.assertNotIn("Auto can change", report)

    def file_report(self, count, *, rotation=0, crop=None, trim=(0, 0), preroll=0, audio=False, **settings):
        import av

        # Exercise the real container and decoder without requiring a ComfyUI installation.
        data = io.BytesIO()
        with av.open(data, "w", format="mp4" if rotation or preroll else "matroska") as output:
            stream = output.add_stream("mpeg4", rate=24)
            stream.width, stream.height = 64, 36
            if audio:
                track = output.add_stream("pcm_s16le", rate=8000, layout="mono")
                sample = av.AudioFrame(format="s16", layout="mono", samples=1000)
                sample.sample_rate = 8000
                sample.planes[0].update(bytes(sample.planes[0].buffer_size))
                for i in range(8):
                    sample.pts = i * sample.samples
                    output.mux(track.encode(sample))
                output.mux(track.encode())
            if rotation:
                if not hasattr(stream, "set_display_rotation"):
                    self.skipTest("Writing rotation metadata requires a recent PyAV")
                stream.set_display_rotation(rotation)
            frame = av.VideoFrame(64, 36, "yuv420p")
            for plane in frame.planes:
                plane.update(bytes(plane.buffer_size))
            for i in range(count):
                frame.pts = i - preroll
                output.mux(stream.encode(frame))
            output.mux(stream.encode())
        draft = SimpleNamespace(
            get_stream_source=lambda: io.BytesIO(data.getvalue()),
            get_active_trim_window=lambda: trim,
            get_active_crop_rect=lambda: crop,
        )
        video = SimpleNamespace(VideoFromFile=SimpleNamespace, VideoFromList=str)
        api = SimpleNamespace(InputImpl=video)
        with patch.dict(sys.modules, {"comfy_api.latest": api}):
            return preflight.render_report(draft, "up3", "2K", "nvfp4", **settings)

    @unittest.skipUnless(importlib.util.find_spec("av"), "Requires PyAV")
    def test_hidden_mp4_preroll_does_not_count_toward_ic_minimum(self):
        with self.assertRaisesRegex(ValueError, "Got 112 frames"):
            self.file_report(136, preroll=24)
        report = self.file_report(148, preroll=24, long_video="windows")
        self.assertIn("124 frames at 24 fps", report)
        self.assertIn("1 x 124 internal frames", report)

    def test_concatenation_uses_display_size_first_rate_and_complete_audio(self):
        api = SimpleNamespace(InputImpl=SimpleNamespace(VideoFromList=SimpleNamespace, VideoFromFile=str))
        conform = Mock(side_effect=lambda n, rate, fps: round(n * fps / rate))
        modules = {
            "comfy_api.latest": api,
            "comfy_api.latest._input_impl.video_types": SimpleNamespace(conformed_frame_count=conform),
        }
        first = ((36, 64), 60, 24, "none")
        second = ((36, 64), 75, 30, "none")
        draft = SimpleNamespace(videos=[first, second], complete_audio=None)
        with (
            patch.dict(sys.modules, modules),
            patch.object(preflight, "_file_info", side_effect=lambda part, _: part),
        ):
            self.assertEqual(preflight.clip_info(draft), ((36, 64), 120, 24, "none"))
            conform.assert_called_with(75, 30, 24)
            draft.videos[1] = (*second[:3], "yes")
            with self.assertRaisesRegex(ValueError, "audio"):
                preflight.clip_info(draft)
            draft.complete_audio = {}
            self.assertEqual(preflight.clip_info(draft)[3], "yes")
            draft.videos[1] = ((64, 36), *second[1:])
            with self.assertRaisesRegex(ValueError, "dimensions"):
                preflight.clip_info(draft)

    def test_joined_clip_falls_back_when_comfyui_moves_its_helper(self):
        api = SimpleNamespace(InputImpl=SimpleNamespace(VideoFromList=SimpleNamespace, VideoFromFile=str))
        parts = [((64, 36), 60, 24, "none"), ((64, 36), 75, 30, "none")]
        draft = SimpleNamespace(videos=parts, complete_audio=None)
        with (
            patch.dict(
                sys.modules, {"comfy_api.latest": api, "comfy_api.latest._input_impl.video_types": None}
            ),
            patch.object(preflight, "_file_info", side_effect=lambda part, _: part),
        ):
            self.assertEqual(preflight.clip_info(draft), ((64, 36), 120, 24, "none"))
            # A short segment still occupies the first output slot.
            parts[1] = ((64, 36), 1, 60, "none")
            self.assertEqual(preflight.clip_info(draft)[1], 61)
            parts[1] = ((64, 36), 5, 16, "none")
            self.assertEqual(preflight.clip_info(draft)[1], 68)
            parts[1] = ((64, 36), 125, Fraction(30000, 1001), "none")
            self.assertEqual(preflight.clip_info(draft)[1], 160)

    def test_flushed_audio_frame_without_timestamp_preserves_audio(self):
        video = SimpleNamespace(type="video", time_base=Fraction(1, 24))
        audio = SimpleNamespace(
            type="audio", codec_context=object(), time_base=Fraction(1, 8000), sample_rate=8000
        )
        frames = [SimpleNamespace(pts=0, time=0, samples=1000), SimpleNamespace(pts=None, time=None)]
        packets = [
            SimpleNamespace(
                stream=video, decode=lambda: [SimpleNamespace(pts=0, format=SimpleNamespace(name="rgb24"))]
            ),
            SimpleNamespace(stream=audio, decode=lambda: frames),
        ]
        container = SimpleNamespace(streams=SimpleNamespace(audio=[audio]), demux=lambda *_: packets)
        av = SimpleNamespace(AudioResampler=lambda **_: SimpleNamespace(resample=lambda frame: [frame]))
        with patch.dict(sys.modules, {"av": av}):
            for duration in (0, 1):
                self.assertEqual(preflight._scan(container, video, 0, duration, None)[2], "yes")

    def test_damaged_color_metadata_is_caught_even_when_frames_decode(self):
        video = SimpleNamespace(type="video", time_base=Fraction(1, 24))
        convert = Mock(side_effect=[None, OSError("invalid color profile")])
        frames = [
            SimpleNamespace(
                pts=i,
                format=SimpleNamespace(name="yuv420p"),
                colorspace=color,
                color_range=1,
                color_primaries=2,
                color_trc=2,
                reformat=convert,
            )
            for i, color in enumerate((2, 2, 18))
        ]
        packet = SimpleNamespace(stream=video, decode=lambda: frames)
        container = SimpleNamespace(streams=SimpleNamespace(audio=[]), demux=lambda *_: [packet])
        with patch.dict(sys.modules, {"av": Mock()}), self.assertRaisesRegex(ValueError, "frame 3 to RGB"):
            preflight._scan(container, video, 0, 0, None)
        self.assertEqual(convert.call_count, 2)

    def test_auto_decoder_is_optional_and_warns_if_damaged(self):
        kwargs = dict(draft=self.frames, sampler="up3", resolution="768p", encoder="nvfp4")
        report = preflight.render_report(**kwargs, decoder="auto")
        self.assertIn("No fast decoder installed", report)
        path = self.root / "vae" / weights.FAST_NAMES[0]
        path.parent.mkdir()
        path.write_bytes(b"partial")
        report = preflight.render_report(**kwargs, decoder="auto")
        self.assertIn("Auto will use the connected VAE", report)
        self.assertIn("Unexpected size", report)
        self.assertIn("Check failed", preflight.render_report(**kwargs, decoder="fast"))
        self.assertNotIn("Unexpected size", preflight.render_report(**kwargs, decoder="standard"))
        with patch.object(weights, "file_status", return_value="Found"):
            for mode in ("fast", "auto"):
                report = preflight.render_report(**kwargs, decoder=mode)
                self.assertEqual(report.count("SHA-256 checked at render time"), 1)
        path.rename(path.with_name(weights.FAST_NAMES[1]))
        with patch.object(weights, "file_status", return_value="Alternate file, unverified"):
            for mode in ("fast", "auto"):
                report = preflight.render_report(**kwargs, decoder=mode)
                self.assertIn("Alternate file, unverified", report)
                self.assertNotIn("SHA-256 checked", report)

    @unittest.skipUnless(importlib.util.find_spec("av"), "Requires PyAV")
    def test_mkv_counts_decoded_frames_at_render_boundaries(self):
        with self.assertRaisesRegex(ValueError, "Got 112 frames"):
            self.file_report(112)
        report = self.file_report(124, long_video="windows")
        self.assertIn("1 x 124 internal frames", report)
        self.assertIn("0.00 GB on disk", report)
        self.assertIn("360 frames at 24 fps", self.file_report(360, long_video="single pass"))

    @unittest.skipUnless(importlib.util.find_spec("av"), "Requires PyAV")
    def test_display_rotation_and_crop_use_display_coordinates(self):
        self.assertIn("Output   1440 x 2560", self.file_report(120, rotation=90))
        report = self.file_report(120, rotation=270, crop=(2, 4, 32, 48))
        self.assertIn("Input   32 x 48", report)

    @unittest.skipUnless(importlib.util.find_spec("av"), "Requires PyAV")
    def test_trim_counts_only_frames_in_the_selected_range(self):
        self.assertIn("120 frames at 24 fps", self.file_report(150, trim=(0.5, 5)))
        with self.assertRaisesRegex(ValueError, "No video frames"):
            self.file_report(120, trim=(6, 1))

    @unittest.skipUnless(importlib.util.find_spec("av"), "Requires PyAV")
    def test_trim_checks_for_audio_samples_in_the_selected_range(self):
        self.assertIn("audio yes", self.file_report(192, trim=(0.5, 5), audio=True))
        self.assertIn("audio none", self.file_report(192, trim=(2, 5), audio=True))

    def test_stage_text_goes_to_active_node(self):
        server = Mock()
        modules = {
            "comfy_execution.utils": SimpleNamespace(
                get_executing_context=lambda: SimpleNamespace(node_id="17")
            ),
            "server": SimpleNamespace(PromptServer=SimpleNamespace(instance=server)),
        }
        with patch.dict(sys.modules, modules):
            progress.stage("Encoding draft")
        server.send_progress_text.assert_called_once_with("Encoding draft", "17")


class Examples(unittest.TestCase):
    @staticmethod
    def workflow(name):
        graph = json.loads((ROOT / "example_workflows" / (name + ".json")).read_text(encoding="utf-8"))
        return {node["type"]: node for node in graph["nodes"]}

    def test_template_thumbnails(self):
        # ComfyUI requests a sibling JPEG with the exact workflow basename, including case.
        folder = ROOT / "example_workflows"
        expected = {path.stem + ".jpg" for path in folder.glob("*.json")}
        thumbnails = {path.name: path for path in folder.glob("*.jpg")}
        self.assertEqual(expected, set(thumbnails))
        for name, path in thumbnails.items():
            with self.subTest(name=name):
                data = path.read_bytes()
                self.assertTrue(data.startswith(b"\xff\xd8\xff") and data.endswith(b"\xff\xd9"))

    def test_video_picker_starts_empty(self):
        for path in (ROOT / "example_workflows").glob("*.json"):
            with self.subTest(name=path.name):
                picker = self.workflow(path.stem).get("LoadVideo")
                if picker:
                    self.assertEqual(picker["widgets_values_named"]["file"], "")
                    self.assertEqual(picker["widgets_values"][0], "")

    def test_setup_and_starters_are_safe_to_queue(self):
        setup = self.workflow("Download Open H3 Models")
        self.assertEqual(
            setup["OpenH3DownloadModels"]["widgets_values"],
            {"variant": "FL2VA", "fast_decoder": False, "action": "check"},
        )
        self.assertIn("PreviewAny", setup)
        preflight = self.workflow("Open H3 Preflight")
        self.assertNotIn("encoder", preflight["OpenH3Preflight"]["widgets_values_named"])
        self.assertIn("PreviewAny", preflight)
        for suffix in ("", " IC"):
            nodes = self.workflow("Open H3 Regenerate 2K" + suffix)
            settings = nodes["OpenH3Regenerate" + suffix.strip()]["widgets_values_named"]
            self.assertEqual((settings["resolution"], settings["framing"]), ("768p", "preserve"))
            self.assertNotIn("MiniMaxH3ProFastSampling", nodes)

    def test_demos_match_readme(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue((ROOT / "docs/examples/hummingbird.mp4").is_file())
        for variant in ("FL2VA", "IC"):
            nodes = self.workflow("Open H3 Hummingbird Demo " + variant)
            self.assertIn("OpenH3ExampleVideo", nodes)
            self.assertEqual(nodes["MiniMaxH3ProFastSampling"]["widgets_values"], ["auto"])
            ic = variant == "IC"
            refiner = nodes["OpenH3RegenerateIC" if ic else "OpenH3Regenerate"]
            settings = refiner["widgets_values_named"]
            self.assertEqual(refiner["widgets_values"], list(settings.values()))
            self.assertIn("> " + settings["prompt"], readme)
            self.assertEqual(settings["resolution"], "2K")
            self.assertEqual((settings["seed"], settings["control_after_generate"]), (42, "fixed"))
            self.assertEqual(settings["decoder"], "standard")
            self.assertEqual(settings["sampler"], "up4" if ic else "3 steps")
            self.assertEqual(settings["sharp"] if ic else settings["start_sigma"], 1.65 if ic else 0)
