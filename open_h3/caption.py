"""Local captioning with ComfyUI's generative Qwen3-VL text encoders."""

import torch
import torch.nn.functional as F

from .video import Draft

INSTRUCTION = (
    "These images are successive frames of a single video in chronological order. "
    "Write one concise paragraph in English as a video generation prompt. "
    "Describe the subjects, appearance, setting, motion in order, camera position and movement, "
    "lighting and visual style. Include readable lettering only if clearly visible. "
    "Avoid guessing names, brands, dates, intentions or other unseen details. "
    "Do not explain the task or mention frames. Return only the paragraph."
)


def keyframes(draft, count):
    source = Draft.read(draft, False)
    frames = source.frames
    indices = torch.linspace(0, len(frames) - 1, min(count, len(frames))).round().long()
    images = frames[indices, ..., :3].float()
    h, w = images.shape[1:3]
    if max(h, w) > 512:
        size = (max(1, round(h * 512 / max(h, w))), max(1, round(w * 512 / max(h, w))))
        images = F.interpolate(
            images.movedim(-1, 1), size, mode="bilinear", align_corners=False, antialias=True
        ).movedim(1, -1)
    return images.contiguous()


def describe(clip, frames, instruction, max_tokens):
    tokens = clip.tokenize(instruction.strip() or INSTRUCTION, image=frames, min_length=1)
    # Some CLIP tokenizers silently ignore image inputs, including H3's own
    # conditioning encoder. Never return a text-only guess about the clip.
    images = sum(
        isinstance(token[0], dict) and token[0].get("type") == "image"
        for batches in tokens.values()
        for batch in batches
        for token in batch
    )
    if images != len(frames):
        raise ValueError("Choose a full Qwen3-VL 2B, 4B or 8B model with vision and generation weights.")
    ids = clip.generate(tokens, do_sample=False, max_length=max_tokens, repetition_penalty=1.05)
    prompt = clip.decode(ids).split("</think>")[-1].strip()
    if not prompt or prompt.startswith("<think>"):
        raise ValueError("No caption returned. Check the Qwen3-VL model and increase max_tokens.")
    return prompt
