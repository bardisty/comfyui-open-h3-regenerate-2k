import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from open_h3 import motion
from open_h3.video import Draft


class Motion(unittest.TestCase):
    def test_temporal_changes_and_static_detail(self):
        guide = torch.rand(1, 24, 7, 4, 6)
        detail = torch.rand(1, 24, 1, 4, 6)
        x = guide + detail
        audio = torch.rand(1, 1, 180)
        hook = motion.MotionGuide(guide, 0.75)

        def apply(video):
            pack = torch.cat([video.reshape(1, 1, -1), audio], -1)
            old = pack.clone()
            result = hook({"denoised": pack})
            self.assertTrue(torch.equal(pack, old))
            self.assertTrue(torch.equal(result[..., video.numel() :], audio))
            return result[..., : video.numel()].reshape_as(video)

        torch.testing.assert_close(apply(x), x)
        jitter = torch.randn_like(x)
        delta = apply(x + jitter) - x
        self.assertLess(delta.diff(dim=2).norm(), jitter.diff(dim=2).norm())
        torch.testing.assert_close(delta.mean(dim=2), jitter.mean(dim=2))
        with self.assertRaisesRegex(ValueError, "packed"):
            hook({"denoised": audio})

    def test_cut_and_single_time_slice(self):
        g = torch.zeros(1, 24, 9, 2, 2)
        g[:, :, 4:] = 3
        weights = motion.temporal_filter(g, 1.0)
        self.assertLess(weights[3, 4].abs(), 1e-8)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(9))
        torch.testing.assert_close(motion.temporal_filter(g[:, :, :1], 1), torch.ones(1, 1))
        torch.testing.assert_close(motion.temporal_filter(g, 0), torch.eye(9))

    def test_reference_preserve_and_center_crop(self):
        images = torch.zeros(6, 4, 12, 3)
        images[:, :, :2] = 1
        source = Draft.read(images, False)
        draft = source.window(2, (4, 4), length=5)
        self.assertFalse(draft.any())
        camera = SimpleNamespace(encode=lambda x: x)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"folder_paths": SimpleNamespace(get_temp_directory=lambda: tmp)}),
        ):
            keep = motion.encode_guide(source, draft, 2, (12, 4), "preserve", camera)
            crop = motion.encode_guide(source, draft, 2, (12, 4), "center crop", camera)
        torch.testing.assert_close(keep, images[1:])
        self.assertFalse(crop.any())
