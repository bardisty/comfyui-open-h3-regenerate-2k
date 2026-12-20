import gc
import sys
import tempfile
import unittest
from contextlib import ExitStack
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from open_h3 import pipeline, video, weights
from open_h3.video import WINDOW, Draft, frame_buffer, stitch, window_count, window_starts


class LongVideos(unittest.TestCase):
    def test_pass_layout(self):
        self.assertEqual(window_starts(124), [0])
        self.assertEqual(window_starts(125), [0, 1])
        self.assertEqual(window_starts(240), [0, 116])
        self.assertEqual(window_starts(253), [0, 64, 129])
        self.assertEqual(window_starts(360), [0, 118, 236])
        for count in range(125, 2000):
            starts = window_starts(count)
            self.assertEqual(len(starts), window_count(count))
            self.assertEqual(starts[0], 0)
            self.assertEqual(starts[-1] + WINDOW, count)
            self.assertTrue(all(0 < b - a <= 120 for a, b in pairwise(starts)))

    def test_pass_count_needs_no_list(self):
        self.assertEqual([window_count(n) for n in (1, 124, 125, 244, 245)], [1, 1, 2, 2, 3])
        self.assertEqual(window_count(124 + 120 * 10**12), 10**12 + 1)

    def test_global_frame_clock_and_audio(self):
        for rate, n in [(Fraction(30), 316), (Fraction(30000, 1001), 1179), (Fraction(15), 160)]:
            frames = torch.arange(n).view(-1, 1, 1, 1).expand(-1, 4, 2, 3) / n
            waveform = torch.arange(44100 * 40).view(1, 1, -1)
            source = Mock()
            source.get_components.return_value = SimpleNamespace(
                frame_rate=rate, images=frames, audio={"waveform": waveform, "sample_rate": 44100}
            )
            draft = Draft.read(source, True)
            source.get_components.assert_called_once()
            self.assertTrue(draft.portrait)
            count = round(n * 24 / rate)
            result = torch.full((count, 4, 2, 3), torch.nan)
            end = 0
            for start in window_starts(count):
                end = stitch(result, draft.window(start, (2, 4)), start, end)
            self.assertEqual(end, count)
            expected = frames[[int(i * rate / 24) for i in range(count)]]
            torch.testing.assert_close(result, expected)
            expected_audio = waveform[..., : round(count * 44100 / 24)]
            torch.testing.assert_close(draft.audio["waveform"], expected_audio)

    def test_blend_only_in_middle_of_overlap(self):
        for count in (125, 192, 240, 244):
            out = torch.empty(count)
            end = stitch(out, torch.zeros(WINDOW), 0, 0)
            start = count - WINDOW
            self.assertEqual(stitch(out, torch.ones(WINDOW), start, end), count)
            self.assertTrue((out[:start] == 0).all())
            self.assertTrue((out[WINDOW:] == 1).all())
            self.assertTrue((out.diff() >= 0).all())
            self.assertEqual(int(((out > 0) & (out < 1)).sum()), min(12 - count % 2, WINDOW - start))
            torch.testing.assert_close(out, 1 - out.flip(0))

    def test_disk_buffer_keeps_views_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as root, patch.object(video, "MEMORY_LIMIT", 1):
            frames = frame_buffer(3, 5, 4, root)
            frames.fill_(0.5)
            view = frames[1:]
            del frames
            gc.collect()
            torch.testing.assert_close(view, torch.full((2, 4, 5, 3), 0.5))
            del view
            gc.collect()
            self.assertEqual(list(Path(root).iterdir()), [])
            with patch("open_h3.video.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(OSError, "GB free"):
                    frame_buffer(3, 5, 4, root)

    def test_pipeline_joins_and_reuses_weights(self):
        for ic in (False, True):
            for crop in (False, True):
                with self.subTest(ic=ic, crop=crop):
                    self.run_pipeline(ic, crop)

    def run_pipeline(self, ic, crop):
        with ExitStack() as stack:
            root = stack.enter_context(tempfile.TemporaryDirectory())
            mm = Mock()
            updates = []
            modules = {
                "comfy": SimpleNamespace(model_management=mm),
                "comfy.model_management": mm,
                "comfy.utils": SimpleNamespace(
                    ProgressBar=lambda total: SimpleNamespace(total=total, update_absolute=updates.append)
                ),
                "folder_paths": SimpleNamespace(
                    get_temp_directory=lambda: root,
                    get_folder_paths=lambda _: [],
                    get_filename_list=lambda _: [],
                    get_output_directory=lambda: root,
                ),
                "comfy_api.latest": SimpleNamespace(
                    InputImpl=SimpleNamespace(VideoFromComponents=lambda x: x),
                    Types=SimpleNamespace(VideoComponents=SimpleNamespace),
                ),
            }
            stack.enter_context(patch.dict(sys.modules, modules))
            stack.enter_context(patch.dict(pipeline.TARGETS, {"test": (64, 32, 30)}))
            stack.enter_context(patch.object(pipeline, "plan", return_value=((64, 32), [], 30)))
            stack.enter_context(patch.object(weights, "plan_install", return_value=({}, {})))
            for name in ("check_base", "check_vae", "encode_prompt", "Refinement", "sample"):
                stack.enter_context(patch.object(pipeline, name))
            model, vae = Mock(), Mock()
            count = 253
            shape = (count, 64, 32, 3) if ic else (count, 32, 64, 3)
            source = torch.arange(count).reshape(-1, 1, 1, 1).expand(shape) / count
            windows = []

            def encode(pixels):
                windows.append(pixels)
                h, w = pixels.shape[1:3]
                return torch.zeros(1, 24, 37, h // 16, w // 16)

            vae.encode.side_effect = encode
            vae.decode.side_effect = lambda _: windows.pop(0).unsqueeze(0)
            pipeline.sample.side_effect = lambda model, ref, cond, initial, anchor, seed: initial
            result, images, latent = pipeline.run(
                source,
                model,
                Mock(),
                vae,
                "street",
                "test",
                "auto",
                "up3" if ic else "3 steps",
                7,
                False,
                long_video="windows",
                **({"framing": "center crop"} if crop else {}),
            )
            self.assertIs(result.images, images)
            self.assertEqual(result.frame_rate, 24)
            if crop:
                torch.testing.assert_close(images, source[:, :, 1:-1] if ic else source[:, 1:-1])
            else:
                # No API framing argument must preserve the input's 2:1 aspect ratio.
                shape = (count, 60, 30, 3) if ic else (count, 30, 60, 3)
                torch.testing.assert_close(images, source[:, :1, :1].expand(shape))
            self.assertEqual(latent["open_h3_window_starts"], [0, 64, 129])
            self.assertEqual(latent["open_h3_frame_count"], len(images))
            self.assertEqual(latent["samples"].shape[:3], (3, 24, 37))
            self.assertEqual(pipeline.encode_prompt.call_count, 3 if ic else 1)
            self.assertEqual(pipeline.sample.call_count, 3)
            pipeline.Refinement.assert_called_once()
            model.clone.assert_called_once()
            self.assertEqual(sorted(updates), updates)
            self.assertEqual(updates[-1], 3 * 5 * pipeline.BLOCKS)
