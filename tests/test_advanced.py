import hashlib
import logging
import os
import sys
import tempfile
import unittest
import weakref
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from safetensors.torch import save_file

from open_h3 import adapters, caption, checkpoints, decode, pipeline, video, weights


class Advanced(unittest.TestCase):
    def test_strength(self):
        self.assertEqual(pipeline.schedule("3 steps", 0), [0.909375, 6 / 7, 2 / 3, 0.0])
        self.assertAlmostEqual(pipeline.schedule("2 steps", 0.7)[1], 42 / 85)
        grid = pipeline.schedule("3 steps", 0.8)
        for actual, expected in zip(grid, [0.8, 24 / 35, 12 / 25, 0], strict=True):
            self.assertAlmostEqual(actual, expected)
        for recipe, value in [("up3", 0.8), ("3 steps", 1.1), ("2 steps", -1)]:
            with self.assertRaisesRegex(ValueError, "start_sigma"):
                pipeline.schedule(recipe, value)

    def test_alignment(self):
        for n in range(125, 361):
            length = video.aligned_frames(n)
            self.assertTrue(n <= length < n + 17)
            self.assertEqual(length % 17, 5)
            self.assertEqual(video.video_length(video.latent_length(length)), length)
        source = video.Draft.read(torch.linspace(0, 1, 150)[:, None, None, None].expand(-1, 2, 4, 3), True)
        padded = source.window(0, (4, 2), 158)
        torch.testing.assert_close(padded[:150], source.frames)
        self.assertTrue(torch.all(padded[150:] == 1))

    def test_memory_policy(self):
        def choose(n=253, mode="auto", target=(1920, 1088), reference=(1344, 768), gpu=16, ram=32):
            return video.pass_length(n, mode, target, reference, gpu << 30, ram << 30)

        self.assertEqual(choose(), 124)
        self.assertEqual(choose(mode="single pass"), 260)
        self.assertEqual(choose(gpu=48), 260)
        self.assertEqual(choose(gpu=48, ram=3), 124)
        self.assertEqual(choose(n=150, target=(1344, 768), reference=None), 158)
        self.assertEqual(choose(n=360, gpu=80), 362)
        self.assertEqual(choose(n=361, gpu=80), 124)
        self.assertEqual(choose(n=150, mode="windows", gpu=80), 124)
        with self.assertRaisesRegex(ValueError, "15 seconds"):
            choose(n=361, mode="single pass")

    def test_internal_audio_boundaries(self):
        encoded = torch.arange(207).view(1, 1, 1, -1)
        self.assertIs(adapters.fit_silence(encoded, 124), encoded)
        for n in (22, 141, 260, 362):
            result = adapters.fit_silence(encoded, n)
            self.assertEqual(result.shape[-1], round(n * 40 / 24))
            torch.testing.assert_close(result[..., :12], encoded[..., :12])
            torch.testing.assert_close(result[..., -12:], encoded[..., -12:])

    def test_caption_samples_full_timeline(self):
        x = torch.linspace(0, 1, 151).view(-1, 1, 1, 1).expand(-1, 2, 4, 3)
        key = caption.keyframes(x, 4)
        torch.testing.assert_close(key, x[::50])
        self.assertEqual(len(caption.keyframes(x[:2], 8)), 2)
        clip = Mock()
        clip.tokenize.return_value = {"qwen": [[({"type": "image"}, 1.0)] * 4]}
        clip.decode.return_value = "<think>test</think> A green car."
        self.assertEqual(caption.describe(clip, key, "", 64), "A green car.")
        self.assertIs(clip.tokenize.call_args.kwargs["image"], key)
        self.assertFalse(clip.generate.call_args.kwargs["do_sample"])
        clip.tokenize.return_value = {"text": [[(42, 1.0)]]}
        with self.assertRaisesRegex(ValueError, "vision"):
            caption.describe(clip, key, "", 64)


class EarlyChecks(unittest.TestCase):
    def setUp(self):
        mock = patch.object(pipeline, "find_files", return_value=({}, {}))
        self.find = mock.start()
        self.addCleanup(mock.stop)

    def check(self, sampler="up3", draft=None, **changes):
        settings = {
            "draft": torch.zeros(120, 32, 64, 3) if draft is None else draft,
            "prompt": "road",
            "resolution": "768p",
            "draft_size": "auto",
            "sampler": sampler,
            "download_missing": False,
            "seed": 1,
            "model": None,
            "clip": None,
            "vae": None,
        }
        settings.update(changes)
        return pipeline.check_before_loading(**{k: v for k, v in settings.items() if v != "unconnected"})

    def test_asks_only_for_connected_models_that_are_not_loaded(self):
        self.assertEqual(self.check(), ["model", "clip", "vae"])
        self.assertEqual(self.check(clip=object()), ["model", "vae"])
        latent = {"samples": torch.zeros(1, 24, 7, 48, 84)}
        self.assertEqual(self.check("3 steps", latent, vae="unconnected"), ["model", "clip"])
        self.find.reset_mock()
        # ComfyUI asks again once the models are ready. refine() repeats the checks with exact values.
        self.assertEqual(self.check("3 steps", prompt="", model=1, clip=1, vae=1), [])
        self.find.assert_not_called()

    def test_mistakes_stop_before_loading(self):
        def video(seconds):
            return Mock(get_duration=Mock(return_value=seconds))

        for message, sampler, changes in (
            ("Describe the scene", "2 steps", {"prompt": " \n"}),
            ("start_sigma", "up4", {"start_sigma": 0.8}),
            ("Motion guidance", "up3", {"motion_guidance": 2}),
            ("Use a 384p", "up3", {"draft_size": "768p"}),
            ("Got 112 frames", "up3", {"draft": torch.zeros(112, 2, 2, 3)}),
            ("Got 96 frames", "hf8", {"draft": video(4.0)}),
            ("IC needs the original", "up3", {"draft": {"samples": None}}),
            ("not a batch", "3 steps", {"draft": {"samples": torch.zeros(2, 24, 37, 4, 2)}}),
            ("both encoder and decoder", "3 steps", {"vae": "unconnected"}),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                if "batch" in message:
                    changes["draft"].update(open_h3_window_starts=[0, 85], open_h3_frame_count=209)
                self.check(sampler, **changes)
        self.find.assert_not_called()

    def test_uncertain_clip_lengths_are_left_to_the_exact_check(self):
        for duration in (Mock(return_value=109 / 24), Mock(side_effect=ValueError("no duration"))):
            self.check(draft=Mock(get_duration=duration))
        unread = Mock()
        self.check("3 steps", unread)
        unread.get_duration.assert_not_called()
        unread.get_components.assert_not_called()

    def test_looks_for_the_files_the_render_uses(self):
        small = {"samples": torch.zeros(1, 24, 7, 48, 84)}
        for upscale, sampler, changes in (
            (True, "3 steps", {}),
            (False, "3 steps", {"draft_size": "768p"}),
            (True, "up3", {"resolution": "2K"}),
            (False, "hf8", {"resolution": "2K"}),
            (False, "3 steps", {"draft": small}),
            (True, "3 steps", {"draft": small, "resolution": "2K"}),
        ):
            with self.subTest(sampler=sampler, changes=list(changes)):
                self.check(sampler, sharp=0.5, decoder="fast", **changes)
                self.assertEqual(
                    self.find.call_args.args, (sampler in pipeline.IC, upscale, 0.5, "fast", False)
                )


class Recovery(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.mm = Mock()

        def non_oom(exc):
            if not isinstance(exc, torch.OutOfMemoryError):
                raise exc

        self.mm.raise_non_oom.side_effect = non_oom
        folders = SimpleNamespace(
            get_output_directory=lambda: str(self.root),
            get_temp_directory=lambda: str(self.root),
            get_folder_paths=lambda category: [self.root / category],
            get_filename_list=lambda _: [],
        )
        self.modules = {
            "comfy": SimpleNamespace(model_management=self.mm),
            "comfy.model_management": self.mm,
            "comfy.utils": SimpleNamespace(ProgressBar=lambda total: Mock(total=total)),
            "folder_paths": folders,
            "nodes": Mock(),
            "comfy_api.latest": SimpleNamespace(
                InputImpl=SimpleNamespace(VideoFromComponents=lambda x: x),
                Types=SimpleNamespace(VideoComponents=SimpleNamespace),
            ),
        }
        stack.enter_context(patch.dict(sys.modules, self.modules))
        self.latent = {
            "samples": torch.randn(2, 24, 37, 4, 2),
            "open_h3_frame_count": 209,
            "open_h3_window_starts": [0, 85],
            "open_h3_crop": [30, 64],
            "open_h3_audio": {"sample_rate": 1200, "waveform": torch.randn(1, 2, 10450)},
        }
        self.vae = Mock()
        self.vae.decode.side_effect = lambda x: torch.full((1, 124, 64, 32, 3), x.mean().item())
        self.args = (None, None, None, self.vae, "", "768p", "auto", "up3", 0, False)

    def test_round_trip_includes_alignment_and_audio(self):
        path = checkpoints.save(self.latent)
        self.assertEqual(checkpoints.filenames(), [path.name])
        loaded = checkpoints.load(path.name)
        torch.testing.assert_close(loaded, self.latent)
        result, images = decode.decode(loaded, self.vae)
        self.assertEqual(images.shape, (209, 64, 30, 3))
        self.assertEqual(result.frame_rate, 24)
        torch.testing.assert_close(result.audio, self.latent["open_h3_audio"])
        torch.testing.assert_close(images[0].mean(), self.latent["samples"][0].mean())
        torch.testing.assert_close(images[-1].mean(), self.latent["samples"][1].mean())

    def test_invalid_checkpoint(self):
        for name in ("../outside.safetensors", "missing.safetensors", ""):
            with self.assertRaises(ValueError):
                checkpoints.load(name)
        for key, value in [
            ("open_h3_frame_count", 1000000000),
            ("open_h3_window_starts", [0, 84]),  # Ends one frame early.
            ("open_h3_window_starts", [0, 124]),  # No overlap.
            ("open_h3_window_starts", [1, 90]),
            ("open_h3_window_starts", [90, 0]),
            ("open_h3_crop", [0, -2]),
            ("samples", torch.empty(2, 24, 34, 4, 2)),
        ]:
            with self.assertRaises(ValueError):
                checkpoints.save({**self.latent, key: value})
        self.assertFalse(checkpoints.filenames())

    def test_checkpoint_paths_are_rejected_before_resolving(self):
        names = (
            "//host/share/x.safetensors",
            "../x.safetensors",
            "/x.safetensors",
            "a/b.safetensors",
            "x.txt",
        )
        if sys.platform == "win32":
            names += (r"\\host\share\x.safetensors", "C:x.safetensors")
        for name in names:
            seen = []

            def record(path, seen=seen):
                seen.append(path)
                return path

            with (
                self.subTest(name=name),
                patch.object(Path, "resolve", record),
                self.assertRaisesRegex(ValueError, "Select a saved"),
            ):
                checkpoints.load(name)
            self.assertEqual(seen, [checkpoints.directory()])

    def test_recover_full_frame_with_audio_and_overlaps(self):
        # Mark the two outer columns that a legacy center crop removes.
        image = torch.zeros(1, 124, 64, 32, 3)
        image[:, :, :, 0, 0] = 1.0
        image[:, :, :, -1, 1] = 1.0
        self.vae.decode.side_effect = lambda _: image.clone()
        legacy = checkpoints.load(checkpoints.save(self.latent).name)
        _, cropped = decode.decode(legacy, self.vae)
        self.assertEqual(cropped.max(), 0)
        latent = {**self.latent, "open_h3_resize": True}
        restored = checkpoints.load(checkpoints.save(latent).name)
        self.assertTrue(restored["open_h3_resize"])
        result, frames = decode.decode(restored, self.vae)
        self.assertEqual(frames.shape, (209, 64, 30, 3))
        self.assertTrue((frames[:, :, 0, 0] > 0.8).all())
        self.assertTrue((frames[:, :, -1, 1] > 0.8).all())
        torch.testing.assert_close(result.audio, self.latent["open_h3_audio"])

    def test_lifecycle(self):
        with patch.object(pipeline, "refine", return_value=self.latent):
            pipeline.run(*self.args)
            self.assertFalse(checkpoints.filenames())
            with patch.object(checkpoints, "save") as save:
                pipeline.run(*self.args, checkpoint="off")
                save.assert_not_called()
            pipeline.run(*self.args, checkpoint="keep")
            self.assertEqual(len(checkpoints.filenames()), 1)
            for path in checkpoints.directory().iterdir():
                path.unlink()

            class Cancel(BaseException):
                pass

            for error, kind in (
                (torch.OutOfMemoryError("failed"), torch.OutOfMemoryError),
                (OSError(28, "failed"), RuntimeError),  # Ignores a new message, so it needs a wrapper.
                (Cancel("failed"), Cancel),
            ):
                with (
                    self.subTest(error=error),
                    patch.object(pipeline, "decode", side_effect=error),
                    self.assertLogs(level="WARNING") as logs,
                    self.assertRaisesRegex(kind, "failed") as raised,
                ):
                    pipeline.run(*self.args)
                (name,) = checkpoints.filenames()
                self.assertIn(name, logs.output[0])
                # Only an error opens ComfyUI's dialog.
                self.assertEqual(name in str(raised.exception), kind is not Cancel)
                torch.testing.assert_close(checkpoints.load(name), self.latent)
                checkpoints.directory().joinpath(name).unlink()

    def test_checkpoints_from_earlier_releases_still_load(self):
        # v0.1.2 spread its windows to end exactly with the clip, off the VAE's grid.
        for count, starts in ((209, [0, 85]), (253, [0, 64, 129]), (360, [0, 118, 236])):
            samples = torch.zeros(len(starts), 24, 37, 4, 2)
            latent = {**self.latent, "samples": samples, "open_h3_frame_count": count}
            path = checkpoints.save({**latent, "open_h3_window_starts": starts})
            loaded = checkpoints.load(path.name)
            self.assertEqual(loaded["open_h3_window_starts"], starts)
            self.assertEqual(len(decode.decode(loaded, self.vae)[1]), count)

    def test_checkpoint_names_and_latest(self):
        self.assertIsNone(checkpoints.latest())
        first, second = (checkpoints.save(self.latent) for _ in range(2))
        self.assertRegex(first.name, r"^h3_\d{8}_\d{6}_30x64_9s_[0-9a-f]{10}\.safetensors$")
        os.utime(first, (1, 1))
        self.assertEqual(checkpoints.latest(), second)
        renamed = first.rename(first.with_name("z.safetensors"))
        self.assertEqual(checkpoints.latest(), second)
        second.unlink()
        self.assertEqual(checkpoints.latest(), renamed)

    def test_a_kept_error_does_not_hold_on_to_frames(self):
        held = []

        class Frames:
            pass

        def refine(*_, **__):
            source = Frames()
            held.append(weakref.ref(source))
            return self.latent

        def broken_decode(*_, **__):
            joined = Frames()
            held.append(weakref.ref(joined))
            raise error

        # An OSError with a number is wrapped, so the frames hang on to its cause.
        for error in (RuntimeError("failed"), OSError(28, "disk full")):
            held.clear()
            with (
                self.subTest(error=error),
                patch.object(pipeline, "refine", refine),
                patch.object(pipeline, "decode", broken_decode),
                self.assertLogs(level="WARNING"),
            ):
                try:
                    pipeline.run(*self.args)
                except RuntimeError as exc:
                    kept = exc
                self.assertIsNotNone(kept.__traceback__)
                self.assertEqual([ref() for ref in held], [None, None])

    def test_final_text_keeps_warnings(self):
        fast = Mock()
        fast.decode.side_effect = torch.OutOfMemoryError("full")
        with (
            patch.object(pipeline, "refine", return_value=self.latent),
            patch.object(pipeline, "prepare_decoder"),
            patch.object(decode, "_fits_memory", return_value=True),
            self.assertLogs(level="INFO") as logs,
        ):
            decoder = pipeline._RenderDecoder("fast", fast)
            with patch.object(pipeline, "_RenderDecoder", return_value=decoder):
                pipeline.run(*self.args, decoder="fast")
            pipeline.run(*self.args)
            with patch.object(checkpoints, "save", side_effect=OSError("disk full")):
                pipeline.run(*self.args)
                with self.assertRaisesRegex(OSError, "disk full"):
                    pipeline.run(*self.args, checkpoint="keep")
        final = [line for line in logs.output if "Video ready" in line]
        self.assertEqual(len(final), 3)
        self.assertIn("Fast decoder unavailable (full). Using the connected VAE.", final[0])
        self.assertTrue(final[1].endswith("Video ready"))
        self.assertTrue(final[2].endswith("No recovery checkpoint was saved (disk full)."))

    def test_fast_decoder_fallback(self):
        fast = Mock()
        fast.decode.side_effect = torch.OutOfMemoryError()
        with patch.object(decode, "_fits_memory", return_value=True), self.assertLogs(level="WARNING"):
            decode.decode(self.latent, self.vae, "fast", fast=fast)
        fast.decode.assert_called_once()
        self.assertEqual(self.vae.decode.call_count, 2)
        fast.decode.side_effect = RuntimeError("broken")
        with (
            patch.object(decode, "_fits_memory", return_value=True),
            self.assertRaisesRegex(RuntimeError, "broken"),
        ):
            decode.decode(self.latent, self.vae, "fast", fast=fast)
        self.assertEqual(self.vae.decode.call_count, 2)
        with patch.object(decode, "_fits_memory", return_value=True), self.assertLogs(level="WARNING"):
            decode.decode(self.latent, self.vae, "auto", fast=fast)
        self.assertEqual(self.vae.decode.call_count, 4)
        fast.decode.side_effect = None
        fast.decode.return_value = torch.zeros(1, 4, 32, 32, 3)
        with patch.object(decode, "_fits_memory", return_value=True), self.assertLogs(level="WARNING"):
            decode.decode(self.latent, self.vae, "auto", fast=fast)
        self.assertEqual(self.vae.decode.call_count, 6)

    def stub_render(self):
        """Run the actual validation and decoder path with a tiny sampling canvas."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 32)}))
        stack.enter_context(patch.object(pipeline, "plan", return_value=((64, 32), [], 32)))
        for name in ("check_base", "encode_prompt", "Refinement", "sample"):
            stack.enter_context(patch.object(pipeline, name))
        stack.enter_context(patch.dict(weights.ASSETS))
        for key in weights.required(True, False):
            asset = weights.ASSETS[key]
            path = self.root / asset.category / asset.name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"ok")
            weights.ASSETS[key] = replace(asset, size=2)
        stack.enter_context(patch.object(weights, "disk_space", return_value=(1, 40_000_000_000)))
        stack.enter_context(
            patch.object(weights, "urlopen", side_effect=AssertionError("Unexpected download"))
        )
        self.vae.latent_channels = 24
        self.vae.not_video = False
        self.vae.encode.return_value = pipeline.sample.return_value = self.latent["samples"][:1]
        draft = torch.zeros(124, 64, 32, 3)
        self.args = (draft, Mock(), Mock(), self.vae, "", "test", "auto", "up3", 0, False)

    def test_decoder_selection_and_download_policy(self):
        self.stub_render()
        with patch.object(weights, "install") as download:
            self.assertIsNone(decode.prepare_decoder("auto", True))
            with self.assertRaises(FileNotFoundError):
                decode.prepare_decoder("fast", False)
            with self.assertRaises(FileNotFoundError):
                pipeline.run(*self.args, decoder="fast")
            pipeline.sample.assert_not_called()
            download.assert_not_called()
        fast = Mock()
        fast.model_size.return_value = 4 << 30
        fast.memory_used_decode.return_value = 6 << 30
        with patch.object(decode, "available_memory", return_value=9 << 30), self.assertLogs(level="WARNING"):
            self.assertFalse(decode._fits_memory(fast, (1, 24, 37, 4, 2)))
        with patch.object(decode, "available_memory", return_value=12 << 30):
            self.assertTrue(decode._fits_memory(fast, (1, 24, 37, 4, 2)))

    def decoder_file(self, filename):
        path = self.root / "vae" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors = {f"blocks.{i}.scale1": torch.ones(1) for i in range(24)}
        save_file({**tensors, "x_embedder.weight": torch.ones(1)}, path)
        return path

    def test_broken_decoder_never_wastes_sampling(self):
        self.stub_render()
        path = self.decoder_file(weights.FAST_NAMES[0])
        data = path.read_bytes()
        asset = replace(weights.ASSETS["fast_vae"], size=len(data), sha256=hashlib.sha256(data).hexdigest())
        with (
            patch.dict(weights.ASSETS, fast_vae=asset),
            patch.object(weights, "install") as install,
        ):
            for corrupted in [data[:-8], data[:-1] + bytes([data[-1] ^ 1])]:
                path.write_bytes(corrupted)
                with self.assertRaisesRegex(ValueError, "Unexpected size|SHA-256"):
                    pipeline.run(*self.args, decoder="fast")
            install.assert_not_called()
            pipeline.sample.assert_not_called()
            with self.assertLogs(level="WARNING"):
                pipeline.run(*self.args, decoder="auto")
            self.vae.decode.assert_called_once()
            install.assert_not_called()

    def test_decoder_download_failure_precedes_sampling(self):
        self.stub_render()
        with (
            patch.object(weights, "install", side_effect=OSError("offline")) as install,
            self.assertRaisesRegex(OSError, "offline"),
        ):
            pipeline.run(*self.args[:-1], download_missing=True, decoder="fast", checkpoint="off")
        install.assert_called_once()
        self.assertEqual(list(install.call_args.args[0]), ["fast_vae"])
        pipeline.sample.assert_not_called()

    def test_decoder_and_adapters_must_fit_together_before_any_download(self):
        self.stub_render()
        adapter = weights.ASSETS["ic"]
        (self.root / adapter.category / adapter.name).unlink()
        free = weights.ASSETS["fast_vae"].size + 1
        with (
            patch.object(weights, "disk_space", return_value=(1, free)),
            patch.object(weights, "install") as install,
            patch.object(pipeline, "prepare_decoder") as prepare,
            self.assertRaisesRegex(OSError, "Need .* GB on the drive"),
        ):
            pipeline.run(*self.args[:-1], True, decoder="fast")
        prepare.assert_not_called()
        install.assert_not_called()
        pipeline.sample.assert_not_called()

    def test_unavailable_adapters_stop_before_hashing_an_installed_decoder(self):
        self.stub_render()
        self.decoder_file(weights.FAST_NAMES[1])
        adapter = weights.ASSETS["ic"]
        file = self.root / adapter.category / adapter.name
        file.unlink()
        with (
            patch.object(pipeline, "prepare_decoder") as prepare,
            patch.object(weights, "disk_space", return_value=(1, 0)),
        ):
            for decoder in ("auto", "fast"):
                with self.assertRaises(FileNotFoundError):
                    pipeline.run(*self.args, decoder=decoder)
                with self.assertRaisesRegex(OSError, "GB on the drive"):
                    pipeline.run(*self.args[:-1], True, decoder=decoder)
            file.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Unexpected size"):
                pipeline.run(*self.args[:-1], True, decoder="fast")
        prepare.assert_not_called()
        pipeline.sample.assert_not_called()

    def test_decoder_is_downloaded_once_before_missing_adapters(self):
        self.stub_render()
        adapter = weights.ASSETS["ic"]
        (self.root / adapter.category / adapter.name).unlink()
        events = []

        def load(_):
            events.append("load")
            return (self.vae,)

        self.modules["nodes"].VAELoader.return_value.load_vae.side_effect = load
        with (
            patch.object(weights, "download", side_effect=lambda key, *_: events.append(key)),
            patch.object(decode, "_fits_memory", return_value=True),
        ):
            pipeline.run(*self.args[:-1], True, decoder="fast")
        self.assertEqual(events, ["fast_vae", "load", "ic"])
        pipeline.sample.assert_called_once()

    def test_failed_checksum_is_cached_until_file_replacement(self):
        path = self.decoder_file(weights.FAST_NAMES[0])
        original = path.read_bytes()
        asset = replace(
            weights.ASSETS["fast_vae"], size=len(original), sha256=hashlib.sha256(original).hexdigest()
        )
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        self.modules["nodes"].VAELoader.return_value.load_vae.return_value = (self.vae,)
        with (
            patch.dict(weights.ASSETS, fast_vae=asset),
            patch.object(weights, "_hash_file", wraps=weights._hash_file) as read,
            patch.object(decode, "stage") as stage,
        ):
            for _ in range(2):
                self.assertIsNone(decode.prepare_decoder("auto", False))
                self.assertEqual(stage.call_args.kwargs["level"], logging.WARNING)
                self.assertIn("SHA-256 mismatch", stage.call_args.args[0])
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                decode.prepare_decoder("fast", False)
            self.assertEqual(read.call_count, 1)
            report = weights.setup(["fast_vae"], {"vae": [path.parent]}, "verify")
            self.assertIn("SHA-256 mismatch", report)
            self.assertEqual(read.call_count, 2)
            replacement = path.with_suffix(".new")
            replacement.write_bytes(original)
            replacement.replace(path)
            self.assertIs(decode.prepare_decoder("auto", False), self.vae)
            self.assertEqual(read.call_count, 3)

    def test_transient_read_error_does_not_poison_decoder_cache(self):
        path = self.decoder_file(weights.FAST_NAMES[0])
        data = path.read_bytes()
        asset = replace(weights.ASSETS["fast_vae"], size=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.modules["nodes"].VAELoader.return_value.load_vae.return_value = (self.vae,)
        with patch.dict(weights.ASSETS, fast_vae=asset):
            with (
                patch.object(weights, "_hash_file", side_effect=OSError("busy")),
                self.assertLogs(level="WARNING"),
            ):
                self.assertIsNone(decode.prepare_decoder("auto", False))
            self.assertIs(decode.prepare_decoder("fast", False), self.vae)

    def test_too_large_decoder_is_released_before_sampling(self):
        self.stub_render()
        self.decoder_file(weights.FAST_NAMES[1])
        self.mm.get_total_memory.return_value = 8 << 30
        references = []
        shapes = []

        def estimate(shape, _):
            shapes.append(shape)
            return 5 << 30

        def load(_):
            fast = Mock(device=torch.device("cpu"), vae_dtype=torch.float16)
            fast.model_size.return_value = 4 << 30
            fast.memory_used_decode.side_effect = estimate
            fast.owner = fast
            references.append(weakref.ref(fast))
            return (fast,)

        def sample(*args):
            self.assertIsNone(references[-1]())
            return self.latent["samples"][:1]

        self.modules["nodes"].VAELoader.return_value.load_vae.side_effect = load
        pipeline.sample.side_effect = sample
        with patch.object(decode, "stage") as stage, patch.object(decode, "available_memory") as available:
            for mode in ("fast", "auto"):
                pipeline.run(*self.args, decoder=mode)
            available.assert_not_called()
            self.mm.free_memory.assert_not_called()
            warnings = [c.args[0] for c in stage.call_args_list if c.kwargs.get("level") == logging.WARNING]
        self.assertEqual(shapes, [(1, 24, 37, 4, 2)] * 2)
        self.assertEqual(len(warnings), 2)
        self.assertIn("8.0 GiB total", warnings[0])
        self.assertEqual(self.vae.decode.call_count, 2)

    def test_capacity_check_keeps_final_memory_check_and_notifies_on_fallback(self):
        self.stub_render()
        self.decoder_file(weights.FAST_NAMES[1])
        fast = Mock()
        fast.model_size.return_value = 4 << 30
        fast.memory_used_decode.return_value = 5 << 30
        self.modules["nodes"].VAELoader.return_value.load_vae.return_value = (fast,)
        self.mm.get_total_memory.return_value = 16 << 30
        with (
            patch.object(decode, "available_memory", return_value=8 << 30) as available,
            patch.object(decode, "stage") as stage,
        ):
            pipeline.run(*self.args, decoder="auto")
        available.assert_called_once_with(fast.device)
        fast.decode.assert_not_called()
        self.mm.free_memory.assert_not_called()
        self.vae.decode.assert_called_once()
        self.assertTrue(any("8.0 GiB available" in c.args[0] for c in stage.call_args_list))

    def test_fast_decoder_matches_setup_and_is_loaded_once_before_sampling(self):
        self.stub_render()
        alternate = self.decoder_file(weights.FAST_NAMES[1])
        broken = self.decoder_file(Path("sub") / weights.FAST_NAMES[0])
        broken.write_bytes(b"partial")
        folders = self.modules["folder_paths"]
        folders.get_filename_list = lambda _: [str(broken.relative_to(self.root / "vae")), alternate.name]
        report = weights.setup(
            ["fast_vae"], {"vae": [self.root / "vae"]}, filenames=folders.get_filename_list
        )
        self.assertIn(str(alternate), report)
        load = self.modules["nodes"].VAELoader.return_value.load_vae
        load.return_value = (self.vae,)
        with patch.object(decode, "_fits_memory", return_value=True):
            load.side_effect = ValueError("unloadable")
            with self.assertRaisesRegex(ValueError, "unloadable"):
                pipeline.run(*self.args, decoder="fast")
            self.vae.encode.assert_not_called()
            pipeline.sample.assert_not_called()
            load.reset_mock()
            load.side_effect = None
            pipeline.run(*self.args, decoder="fast")
            load.assert_called_once_with(alternate.name)
            pipeline.sample.assert_called_once()

    def test_invalid_inputs_stop_before_fast_decoder_setup(self):
        self.stub_render()
        with (
            patch.object(pipeline, "prepare_decoder") as prepare,
            patch.object(weights, "install") as install,
        ):
            for decoder in ("auto", "fast"):
                for sampler, count, error in (
                    ("3 steps", 124, "Describe the scene"),
                    ("up3", 112, "Got 112"),
                ):
                    with (
                        self.subTest(decoder=decoder, sampler=sampler),
                        self.assertRaisesRegex(ValueError, error),
                    ):
                        pipeline.run(self.args[0][:count], *self.args[1:7], sampler, 0, True, decoder=decoder)
            prepare.assert_not_called()
            install.assert_not_called()
            pipeline.sample.assert_not_called()

    def test_combined_checks_temporary_space_before_and_after_decoder(self):
        clip = torch.zeros(1).expand(240, 576, 1024, 3)
        low, high = (1, 9_000_000_000), (1, 15_000_000_000)
        for readings in ([low], [high, low]):
            with (
                self.subTest(readings=readings),
                patch.object(pipeline, "check_base"),
                patch.object(pipeline, "check_vae"),
                patch.object(pipeline, "disk_space", side_effect=readings),
                patch.object(pipeline, "prepare_decoder", return_value=None) as prepare,
                patch.object(weights, "plan_install", return_value=({}, {})) as plan,
                patch.object(weights, "install") as install,
                self.assertRaisesRegex(OSError, "10.6 GB free"),
            ):
                pipeline.run(
                    clip,
                    Mock(),
                    Mock(),
                    self.vae,
                    "road",
                    "2K",
                    "auto",
                    "up3",
                    0,
                    True,
                    decoder="fast",
                    long_video="windows",
                )
            self.assertEqual(prepare.call_count, len(readings) - 1)
            install.assert_not_called()
            self.assertEqual(plan.call_count, len(readings) - 1)
            self.vae.encode.assert_not_called()

    def test_auto_rechecks_memory_after_fast_decoder_load(self):
        self.stub_render()
        self.mm.get_free_memory.side_effect = [64 << 30, 1 << 30]
        with (
            patch.object(pipeline, "available_memory", return_value=32 << 30),
            patch.object(pipeline, "prepare_decoder", return_value=self.vae) as prepare,
            patch.object(decode, "_fits_memory", return_value=True),
        ):
            draft = torch.zeros(150, 64, 32, 3)
            _, _, latent = pipeline.run(draft, *self.args[1:], decoder="auto")
        prepare.assert_called_once_with("auto", False, path=None)
        self.assertEqual(latent["open_h3_window_starts"], [0, 34])
        self.assertEqual(pipeline.sample.call_count, 2)

    def test_insufficient_temporary_space_stops_before_downloads_or_sampling(self):
        clip = torch.zeros(1).expand(240, 576, 1024, 3)
        with (
            patch.object(pipeline, "check_base"),
            patch.object(pipeline, "check_vae"),
            patch.object(pipeline, "disk_space", return_value=(1, 9_000_000_000)),
            patch.object(weights, "plan_install") as plan,
            patch.object(pipeline, "sample") as sample,
            self.assertRaisesRegex(OSError, "10.6 GB free"),
        ):
            pipeline.refine(
                clip,
                Mock(),
                Mock(),
                self.vae,
                "road",
                "2K",
                "auto",
                "3 steps",
                42,
                True,
                long_video="windows",
            )
        plan.assert_not_called()
        sample.assert_not_called()
        self.vae.encode.assert_not_called()

    def test_automatic_oom_retry(self):
        self.mm.get_free_memory.return_value = 64 << 30
        self.vae.encode.side_effect = lambda x: torch.empty(1, 24, video.latent_length(len(x)), 2, 4)
        model = Mock()
        inputs = (
            torch.zeros(150, 32, 64, 3),
            model,
            Mock(),
            self.vae,
            "road",
            "test",
            "auto",
            "3 steps",
            0,
            False,
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(weights, "plan_install", return_value=({}, {})))
            for name in ("check_base", "check_vae", "encode_prompt", "Refinement"):
                stack.enter_context(patch.object(pipeline, name))
            stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 32)}))
            stack.enter_context(patch.object(pipeline, "plan", return_value=((64, 32), [], 32)))
            stack.enter_context(patch.object(pipeline, "available_memory", return_value=32 << 30))
            sample = stack.enter_context(patch.object(pipeline, "sample"))
            window = torch.zeros(1, 24, 37, 2, 4)
            attempts = iter([torch.OutOfMemoryError(), window, window])
            read, drafts, held = pipeline.Draft.read, [], []

            def keep_draft(*args):
                drafts.append(read(*args))
                return drafts[-1]

            def sample_once(*_):
                held.append(drafts[0].frames is not None)
                if isinstance(result := next(attempts), Exception):
                    raise result
                return result

            sample.side_effect = sample_once
            bars = []

            def new_bar(total):
                bars.append(Mock(total=total))
                return bars[-1]

            progress = pipeline.Progress()
            with (
                patch.object(self.modules["comfy.utils"], "ProgressBar", new_bar),
                patch.object(pipeline.Draft, "read", keep_draft),
                self.assertLogs(level="WARNING"),
            ):
                result = pipeline.refine(*inputs, progress=progress)
            # Only an attempt that may be repeated keeps the source in memory while sampling.
            self.assertEqual(held, [True, False, False])
            # The first attempt got further than the second one starts, so it needs a new bar.
            self.assertEqual([bar.total for bar in bars[1:]], [5 * pipeline.BLOCKS, 10 * pipeline.BLOCKS])
            self.assertEqual([len(c.args[0]) for c in self.vae.encode.call_args_list], [158, 124, 124])
            self.assertEqual(result["open_h3_window_starts"], [0, 34])
            sample.side_effect = torch.OutOfMemoryError()
            with self.assertRaises(torch.OutOfMemoryError):
                pipeline.refine(*inputs, long_video="single pass")
            sample.side_effect = RuntimeError("cancel")
            with self.assertRaisesRegex(RuntimeError, "cancel"):
                pipeline.refine(*inputs)
            self.assertEqual(sample.call_count, 5)

    def test_guidance_per_window_and_disabled_path(self):
        frames = torch.linspace(0, 1, 132)[:, None, None, None].expand(-1, 32, 64, 3)
        model = Mock()
        patched = model.clone.return_value
        patched.clone.side_effect = [Mock(), Mock()]

        def encode(x):
            return torch.full((1, 24, 37, x.shape[1] // 16, x.shape[2] // 16), x[0, 0, 0, 0].item())

        self.vae.encode.side_effect = encode
        inputs = (frames, model, Mock(), self.vae, "road", "test", "auto", "up3", 5, False)
        z = torch.ones(1, 24, 37, 2, 4)
        with ExitStack() as stack:
            for name in ("check_base", "check_vae", "load_upscaler", "encode_prompt", "Refinement"):
                stack.enter_context(patch.object(pipeline, name))
            stack.enter_context(
                patch.object(weights, "plan_install", return_value=({"upscaler": "test"}, {}))
            )
            stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 32)}))
            stack.enter_context(patch.object(pipeline, "plan", return_value=((32, 32), [(64, 32)], 32)))
            stack.enter_context(patch.object(pipeline, "upscale", return_value=z))
            sample = stack.enter_context(patch.object(pipeline, "sample", return_value=z))
            pipeline.refine(*inputs, long_video="windows")
            self.assertEqual(self.vae.encode.call_count, 2)
            self.assertIs(sample.call_args.args[0], patched)
            self.assertIs(sample.call_args.args[3], z)
            patched.clone.assert_not_called()
            sample.reset_mock()
            result = pipeline.refine(*inputs, long_video="windows", motion_guidance=0.7)
            self.assertEqual(self.vae.encode.call_count, 6)
            self.assertEqual(result["open_h3_window_starts"], [0, 17])
            self.assertEqual(patched.clone.call_count, 2)
            for i, call in enumerate(sample.call_args_list):
                hook = call.args[0].set_model_sampler_post_cfg_function
                hook.assert_called_once()
                ref = hook.call_args.args[0].guide
                self.assertEqual(ref.shape, z.shape)
                self.assertEqual(ref.flatten()[0], frames[i * 17, 0, 0, 0])
                torch.testing.assert_close(call.args[3], torch.lerp(z, ref, 0.7))
            patched.set_model_sampler_post_cfg_function.assert_not_called()
            with self.assertRaisesRegex(ValueError, "guidance"):
                pipeline.refine(*inputs, motion_guidance=-0.1)

    def test_native_handoff(self):
        z = torch.rand(1, 24, 7, 48, 84)
        nested = SimpleNamespace(is_nested=True, tensors=[z, torch.rand(1, 32, 2, 37)])
        with ExitStack() as stack:
            stack.enter_context(patch.object(weights, "plan_install", return_value=({}, {})))
            for name in ("check_base", "encode_prompt", "Refinement"):
                stack.enter_context(patch.object(pipeline, name))
            sample = stack.enter_context(patch.object(pipeline, "sample", return_value=z))
            inputs = ({"samples": nested}, Mock(), Mock(), None, "road", "768p", "auto")
            result = pipeline.refine(
                *inputs, "3 steps", 1, False, audio={"waveform": torch.zeros(1, 2, 1200), "sample_rate": 1200}
            )
            self.assertEqual(result["open_h3_frame_count"], 22)
            self.assertEqual(result["open_h3_audio"]["waveform"].shape[-1], 1100)
            self.assertIs(sample.call_args.args[3], z)
            square = torch.rand(1, 24, 7, 48, 48)
            sample.return_value = square
            result = pipeline.refine({"samples": square}, *inputs[1:], "3 steps", 1, False)
            self.assertEqual(result["open_h3_crop"], [768, 768])
            self.assertIs(sample.call_args.args[3], square)
            with self.assertRaisesRegex(ValueError, "IC needs"):
                pipeline.refine(*inputs, "up3", 1, False)

    def test_refine_recovered_latent_uses_display_aspect_ratio(self):
        z = torch.zeros(1, 24, 7, 48, 84)
        latent = {"samples": z, "open_h3_crop": [1344, 756], "open_h3_resize": True}
        draft = checkpoints.load(checkpoints.save(latent).name)
        with ExitStack() as stack:
            stack.enter_context(patch.object(weights, "plan_install", return_value=({}, {})))
            for name in ("check_base", "encode_prompt", "Refinement"):
                stack.enter_context(patch.object(pipeline, name))
            stack.enter_context(patch.object(pipeline, "sample", return_value=z))
            result = pipeline.refine(
                draft, Mock(), Mock(), None, "road", "768p", "auto", "3 steps", 1, False, framing="preserve"
            )
        self.assertEqual(result["open_h3_crop"], [1344, 756])
        self.assertTrue(result["open_h3_resize"])
