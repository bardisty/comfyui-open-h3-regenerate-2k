import sys
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from open_h3 import lips, tracking


def video(images, fps=24, audio=None):
    return SimpleNamespace(get_components=lambda: SimpleNamespace(images=images, frame_rate=fps, audio=audio))


class Tracking(unittest.TestCase):
    def test_two_faces_reversed_order_and_missed_frame(self):
        a = (10, 20, 30, 0.95)
        b = (80, 40, 28, 0.82)
        seq = [(False, [a, b]), (False, [b]), (False, [b, (18, 20, 30, 0.9)])]
        tracks = tracking.track_mouths(seq, 3)
        self.assertEqual([len(row) for row in tracks], [2, 2, 2])
        np.testing.assert_allclose(tracks[1], [[14, 20, 30], [80, 40, 28]])

    def test_gap_limit_and_cut(self):
        a = (20, 10, 32, 0.94)
        seq = [(False, [a]), (False, []), (True, [a])] + [(False, [])] * 4 + [(False, [a])]
        tracks = tracking.track_mouths(seq, len(seq))
        self.assertEqual([len(row) for row in tracks], [1, 0, 1, 0, 0, 0, 0, 1])

    def test_weak_track_and_isolated_false_positive(self):
        weak = (14, 13, 30, 0.65)
        with self.assertLogs(level="WARNING"):
            tracks = tracking.track_mouths([(False, [weak, (80, 40, 28, 0.74)]), (False, [weak])], 2)
        self.assertEqual(tracks, [[], []])

    def test_feather_coverage_edges_and_overlap(self):
        args = ((64, 64), (1, 1, 0, 0))
        a = [(30, 33, 34)]
        hard = lips.mouth_mask(a, *args, 1, 0)
        soft = lips.mouth_mask(a, *args, 1, 5)
        self.assertGreater(soft[(soft > 0) & (soft < 1)].numel(), 0)
        self.assertEqual(soft[34, 30], 1)
        self.assertEqual(hard.unique().tolist(), [0, 1])
        self.assertGreater(lips.mouth_mask(a, *args, 1.4, 0).sum(), hard.sum())
        torch.testing.assert_close(lips.mouth_mask(a + a, *args, 1, 5), soft)
        partial = lips.mouth_mask([(0, 0, 50), (600, 700, 50)], *args, 1, 2)
        self.assertEqual(partial[0, 0], 1)
        self.assertFalse(partial[:, -1].any())

    def test_center_crop_recreates_draft_and_display_crops(self):
        self.assertEqual(
            lips.source_transform((1024, 768), (1440, 1080), "preserve"), (1.40625, 1.40625, 0, 0)
        )
        # Exact center crop from a tall square area within landscape footage,
        # then H3 takes a 1080-row display slice from a 1088-row decode.
        sx, sy, tx, ty = lips.source_transform((1344, 1024), (1920, 1080), "center crop (768p draft)")
        self.assertEqual((sx, sy, tx, ty), (1920 / 1344, 1088 / 768, 0, -128 * 1088 / 768 - 4))
        sy2, sx2, ty2, tx2 = lips.source_transform((1024, 1344), (1080, 1920), "center crop (768p draft)")
        self.assertEqual((sx, sy, tx, ty), (sx2, sy2, tx2, ty2))
        with self.assertRaisesRegex(ValueError, "framing"):
            lips.source_transform((100, 100), (64, 64), "other")


class Protect(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        temp = stack.enter_context(tempfile.TemporaryDirectory())
        self.mm = Mock()
        self.bar = Mock()
        modules = {
            "comfy": SimpleNamespace(model_management=self.mm),
            "comfy.model_management": self.mm,
            "comfy.utils": SimpleNamespace(ProgressBar=self.bar),
            "folder_paths": SimpleNamespace(get_temp_directory=lambda: temp),
            "comfy_api.latest": SimpleNamespace(
                InputImpl=SimpleNamespace(VideoFromComponents=lambda x: x),
                Types=SimpleNamespace(VideoComponents=SimpleNamespace),
            ),
        }
        stack.enter_context(patch.dict(sys.modules, modules))
        self.detector = stack.enter_context(patch.object(tracking, "load_detector"))
        self.draft = torch.ones(4, 16, 24, 3)
        self.refined = torch.zeros_like(self.draft)

    def test_manual_mask_strength_resizes_and_does_not_modify_inputs(self):
        alpha = torch.zeros(1, 8, 12)
        alpha[:, :, :6] = 1
        out, frames, preview = lips.protect(self.draft, self.refined, strength=0.6, mask=alpha, feather=0)
        self.detector.assert_not_called()
        self.assertIs(out.images, frames)
        self.assertEqual(out.frame_rate, 24)
        self.assertFalse(self.refined.any())
        self.assertTrue(self.draft.all())
        torch.testing.assert_close(frames[..., 0], preview)
        torch.testing.assert_close(frames[:, :, 0], torch.full((4, 16, 3), 0.6))
        self.assertFalse(frames[:, :, -1].any())

    def test_zero_and_empty_detection_preserve_original_result(self):
        _, frames, preview = lips.protect(self.draft, self.refined, strength=0)
        self.detector.assert_not_called()
        self.assertEqual(frames.data_ptr(), self.refined.data_ptr())
        self.assertFalse(preview.any())
        with (
            patch.object(tracking, "detections", return_value=[(False, [])] * 4),
            self.assertLogs(level="WARNING"),
        ):
            _, frames, preview = lips.protect(self.draft, self.refined)
        self.assertEqual(frames.data_ptr(), self.refined.data_ptr())
        self.assertFalse(preview.any())

    def test_auto_uses_draft_and_preserves_unmasked_pixels(self):
        seq = [(False, [(10, 8, 14, 0.93)])] * 4
        target = torch.rand_like(self.refined)
        with patch.object(tracking, "detections", return_value=seq) as detect:
            _, frames, preview = lips.protect(self.draft, target, feather=0)
        self.assertIs(detect.call_args.args[1], self.draft)
        self.assertTrue((frames[:, 8, 10] == 1).all())
        self.assertTrue(torch.equal(frames[preview == 0], target[preview == 0]))
        self.bar.return_value.update_absolute.assert_called_with(8)

    def test_source_rate_and_audio_override(self):
        draft = torch.arange(5).reshape(-1, 1, 1, 1).expand(5, 8, 12, 3) / 5
        audio = {"sample_rate": 2400, "waveform": torch.ones(1, 2, 500)}
        src = video(draft, 30, audio)
        original, frames, _ = lips.protect(src, self.refined, mask=torch.ones(1, 8, 12), feather=0)
        torch.testing.assert_close(frames[:, 4, 6, 0], torch.tensor([0, 0.2, 0.4, 0.6]))
        self.assertEqual(original.audio["waveform"].shape[-1], 400)
        override = {**audio, "waveform": torch.zeros(1, 2, 500)}
        result, _, _ = lips.protect(src, video(self.refined, audio=override), strength=0)
        self.assertFalse(result.audio["waveform"].any())

    def test_batched_masks_follow_global_clock_across_windows(self):
        src = video(torch.ones(300, 4, 4, 3), 30)
        refined = torch.zeros(240, 4, 4, 3)
        for n in (240, 300):
            masks = torch.arange(n).reshape(n, 1, 1).expand(n, 4, 4) / n
            _, frames, _ = lips.protect(src, refined, mask=masks, feather=0)
            expected = masks[torch.arange(240) * n // 240]
            torch.testing.assert_close(frames[..., 1], expected)

    def test_feather_manual_and_invalid_mask(self):
        mask = torch.zeros(16, 24)
        mask[:, 12:] = 1
        out = lips.manual_mask(mask, (24, 16), 4)
        self.assertTrue(0 < out[0, 11] < out[0, 12] < 1)
        self.assertTrue((out[:, 0] == 0).all() and (out[:, -1] == 1).all())
        for bad in (torch.ones(2, 4, 4), torch.tensor([[float("nan")]]), torch.ones(1, 0, 1)):
            with self.assertRaisesRegex(ValueError, "mask"):
                lips.protect(self.draft, self.refined, mask=bad)
        self.detector.assert_not_called()

    def test_unmatched_video_and_cancellation(self):
        for result in [self.refined[:3], video(self.refined, 30)]:
            with self.assertRaisesRegex(ValueError, "24 fps"):
                lips.protect(self.draft, result)
        self.detector.assert_not_called()
        self.mm.throw_exception_if_processing_interrupted.side_effect = RuntimeError("cancel")
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            lips.protect(self.draft, self.refined, mask=torch.ones(16, 24))

    def test_roi_composite_matches_full_frame_bicubic(self):
        torch.manual_seed(0)
        src = torch.rand(24, 36, 3)
        dst = torch.rand(48, 72, 3)
        tr = lips.source_transform((36, 24), (72, 48), "preserve")
        for r0, r1, c0, c1 in [(0, 10, 0, 14), (16, 32, 24, 48), (36, 48, 56, 72)]:
            mask = torch.zeros(48, 72)
            mask[r0:r1, c0:c1] = 1.0
            alpha = lips.manual_mask(mask, (72, 48), 4)
            got = dst.clone()
            lips.composite(got, src, alpha, tr)
            # Full-frame bicubic reference
            xs = (torch.arange(72, dtype=torch.float32) + 0.5) * (2 / (36 * tr[0])) - 1
            ys = (torch.arange(48, dtype=torch.float32) + 0.5) * (2 / (24 * tr[1])) - 1
            grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1)[None]
            patch = (
                torch.nn.functional.grid_sample(
                    src.movedim(-1, 0)[None], grid, mode="bicubic", padding_mode="border", align_corners=False
                )[0]
                .movedim(0, -1)
                .clamp(0, 1)
            )
            expected = torch.lerp(dst, patch, alpha.unsqueeze(-1))
            torch.testing.assert_close(got, expected, atol=1e-4, rtol=1e-4)

    def test_detections_reuses_repeated_source_frames(self):
        detector = Mock()
        detector.detect.return_value = (1, np.array([[0, 0, 20, 24, 0, 0, 0, 0, 0, 0, 6, 16, 12, 16, 0.95]]))
        frames = torch.rand(3, 32, 48, 3)
        fake_cv2 = SimpleNamespace(
            INTER_AREA=3,
            resize=lambda img, size, interpolation=None: np.zeros((size[1], size[0], 3), dtype=img.dtype),
            absdiff=lambda a, b: np.zeros_like(a),
        )
        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            rows = list(tracking.detections(detector, frames, [0, 0, 1, 1, 1, 2], None))
        self.assertEqual(detector.detect.call_count, 3)
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0][1], rows[1][1])
        self.assertFalse(rows[1][0])
