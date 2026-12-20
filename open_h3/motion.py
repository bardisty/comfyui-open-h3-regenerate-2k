"""Experimental temporal guidance for the video part of H3's denoised prediction."""

from pathlib import Path

import torch

from .video import FPS, Draft, encode_video, frame_buffer


def encode_guide(source, pixels, start, size, framing, vae):
    """Encode a motion reference on the same spatial and temporal grid as the prediction."""
    import folder_paths

    length = len(pixels)
    real_frames = min(length, source.count - start)
    if framing == "center crop":
        # The draft has already been cropped. Avoid a different crop at the target ratio.
        source, start = Draft(pixels, FPS, length, None), 0
    temp = Path(folder_paths.get_temp_directory())
    temp.mkdir(exist_ok=True, parents=True)
    buffer = frame_buffer(length, *size, temp)
    return encode_video(vae, source.window(start, size, length, preserve=True, out=buffer), real_frames)


def temporal_filter(guide, strength):
    """Minimize squared prediction error plus disagreement with the guide's temporal differences.

    For each latent feature, smooth the *difference* between prediction and guide
    by solving (I + lambda D.T D) residual = prediction - guide. D takes consecutive
    differences. Time-independent detail is unconstrained, including at the ends.
    """
    n = guide.shape[2]
    eye = torch.eye(n, dtype=torch.float32, device="cpu")
    if n == 1:
        return eye
    diff = eye.diff(dim=0)
    # Reduce coupling across unusually large changes, e.g. a hard cut.
    delta = guide.float().diff(dim=2).square().mean((0, 1, 3, 4)).cpu()
    scale = delta.median().clamp_min(1e-6)
    weights = (3 * scale / delta.clamp_min(1e-6)).clamp_max(1).square()
    penalty = 4 * strength**2
    return torch.linalg.solve(eye + penalty * (diff.T * weights) @ diff, eye)


class MotionGuide:
    """One post-CFG hook per sampling window. Audio stays exactly as predicted."""

    def __init__(self, guide, strength):
        self.guide = guide.detach()
        self.filter = temporal_filter(self.guide, strength)
        self._kernel = None

    def __call__(self, args):
        packed = args["denoised"]
        guide = self.guide
        n = guide[0].numel()
        if packed.ndim != 3 or packed.shape[1] != 1 or packed.shape[-1] < n:
            raise ValueError("Expected ComfyUI's packed H3 video and audio prediction.")
        result = packed.clone()
        video = result[:, :, :n].view(len(packed), *guide.shape[1:])
        if self._kernel is None or self._kernel.device != packed.device:
            self._kernel = self.filter.to(packed.device)
        kernel = self._kernel
        # Bound extra GPU storage for 2K and 4K passes.
        for i in range(0, video.shape[1], 4):
            block = video[:, i : i + 4]
            target = guide[:, i : i + 4].to(device=packed.device, dtype=torch.float32)
            residual = (block.float() - target).flatten(3)
            update = (kernel @ residual).reshape_as(block)
            block.copy_(target + update)
        return result
