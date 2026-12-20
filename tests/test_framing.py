import unittest

import torch
import torch.nn.functional as F

from open_h3 import pipeline
from open_h3.video import Draft, canvas, fit_size, restore_size


class Framing(unittest.TestCase):
    def test_preserve(self):
        for source, resolution, display in [
            ((1024, 768), "1080p", (1440, 1080)),
            ((480, 800), "1080p", (1080, 1800)),
            ((1000, 1000), "2K", (1440, 1440)),
            ((900, 1600), "4K", (2160, 3840)),
            ((1920, 1080), "768p", (1344, 756)),
            ((2520, 1080), "1080p", (1920, 822)),
            ((1080, 2520), "1080p", (822, 1920)),
            ((480, 800), "768p", (768, 1280)),
        ]:
            with self.subTest(source=source, resolution=resolution):
                for ic in (True, False):
                    size, stages, target, actual = pipeline.geometry(
                        resolution, "auto", ic, source, "preserve"
                    )
                    self.assertEqual(actual, display)
                    self.assertEqual(target, canvas(display))
                    self.assertEqual(stages[-1], target)
                    for w, h in [size, *stages]:
                        self.assertEqual((w % 32, h % 32), (0, 0))
                        self.assertEqual(w > h, source[0] > source[1])

    def test_4k_uses_matching_intermediate(self):
        self.assertEqual(
            pipeline.geometry("4K", "auto", True, (480, 800), "preserve"),
            ((768, 1280), [(1440, 2400), (2176, 3616)], (2176, 3616), (2160, 3600)),
        )
        self.assertEqual(
            pipeline.geometry("4K", "auto", True, (480, 800), "center crop"),
            ((768, 1344), [(1440, 2560), (2176, 3840)], (2176, 3840), (2160, 3840)),
        )

    def test_legacy_and_native_sizes(self):
        self.assertEqual(
            pipeline.geometry("1080p", "auto", False, (1024, 768), "center crop"),
            ((1344, 768), [(1920, 1088)], (1920, 1088), (1920, 1080)),
        )
        self.assertEqual(
            pipeline.geometry("768p", "768p", False, (1024, 768), "preserve"),
            ((1024, 768), [], (1024, 768), (1024, 768)),
        )
        self.assertEqual(
            pipeline.geometry("1080p", "auto", False, (512, 512), "preserve", latent_size=(512, 512)),
            ((512, 512), [(1088, 1088)], (1088, 1088), (1080, 1080)),
        )
        with self.assertRaisesRegex(ValueError, "preserve"):
            pipeline.geometry("768p", "auto", False, (512, 512), "center crop", latent_size=(512, 512))

    def test_large_native_latent_skips_smaller_intermediate(self):
        for edge in (1440, 1792, 2176):
            size = (edge, edge)
            _, stages, target, display = pipeline.geometry(
                "4K", "auto", False, size, "preserve", latent_size=size
            )
            self.assertEqual(display, (2160, 2160))
            self.assertEqual(target, (2176, 2176))
            self.assertEqual(stages, [] if size == target else [target])

    def test_size_limits_and_aspect_error(self):
        for w, h, keep in pipeline.TARGETS.values():
            for sw, sh in [(5, 4), (9, 16), (1, 1), (17, 9), (721, 503), (5000, 1), (1, 5000)]:
                ow, oh = fit_size((sw, sh), (w, keep))
                self.assertTrue(2 <= min(ow, oh) <= keep and max(ow, oh) <= w)
                self.assertEqual((ow % 2, oh % 2), (0, 0))
                self.assertLessEqual(abs(ow * sh - oh * sw) / max(sw, sh), 2)
                self.assertLessEqual(max(canvas((ow, oh))), w)
                self.assertLessEqual(min(canvas((ow, oh))), h)

    def test_edge_markers_survive_draft_and_restore(self):
        source = torch.zeros(7, 42, 68, 3)
        source[:, :, :3, 0] = 1
        source[:, :, -3:, 1] = 1
        source[:, :3, :, 2] = 1
        source[:, -3:, :, 2] = 0.5
        for frames in [source, source.transpose(1, 2)]:
            h, w = frames.shape[1:3]
            draft = Draft.read(frames, False)
            aligned = canvas((w, h))
            pixels = draft.window(0, aligned, 7, preserve=True)
            restored = restore_size(pixels, w, h)
            self.assertEqual(restored.shape, frames.shape)
            for i, j in [(0, 0), (0, -1), (-1, 0), (-1, -1)]:
                torch.testing.assert_close(restored[:, i, j], frames[:, i, j])
            self.assertFalse(torch.equal(draft.window(0, aligned, 7)[0, 0, 0], frames[0, 0, 0]))

    def test_chunked_resize_reuses_decoder_storage(self):
        frames = torch.rand(3, 11, 64, 96).movedim(0, -1)
        expected = F.interpolate(
            frames.movedim(-1, 1), (60, 92), mode="bilinear", align_corners=False, antialias=True
        ).movedim(1, -1)
        self.assertIs(restore_size(frames, 96, 64), frames)
        result = restore_size(frames, 92, 60)
        self.assertEqual(result.data_ptr(), frames.data_ptr())
        torch.testing.assert_close(result, expected)
