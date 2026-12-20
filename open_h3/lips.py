"""Restore original mouth motion after decoding, on the final joined 24 fps timeline."""

import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import tracking
from .pipeline import DRAFTS
from .video import FPS, Draft, canvas, frame_buffer

CROP_SIZES = {f"center crop ({name} draft)": size for name, size in DRAFTS.items()}
FRAMINGS = ("preserve", *CROP_SIZES)


def source_transform(source, target, framing):
    """Map source pixel edges through the draft crop and final H3 display crop."""
    sw, sh = source
    w, h = target
    if framing == "preserve":
        return w / sw, h / sh, 0, 0
    if framing not in CROP_SIZES:
        raise ValueError("Choose the framing used for refinement.")
    dw, dh = CROP_SIZES[framing]
    if sh > sw:
        dw, dh = dh, dw
    scale = max(dw / sw, dh / sh)
    rw, rh = round(sw * scale), round(sh * scale)
    aw, ah = canvas(target)
    left = ((rw - dw) // 2) * aw / dw + (aw - w) // 2
    top = ((rh - dh) // 2) * ah / dh + (ah - h) // 2
    return rw / sw * aw / dw, rh / sh * ah / dh, -left, -top


def mouth_mask(mouths, size, transform, coverage, feather):
    w, h = size
    sx, sy, tx, ty = transform
    mask = np.zeros((h, w), dtype=np.float32)
    for x, y, height in mouths:
        cx, cy = x * sx + tx, (y + 0.03 * height) * sy + ty
        rx, ry = height * sx * 0.35 * coverage, height * sy * 0.24 * coverage
        # Keep the center opaque, even on a very small or foreshortened face.
        fade = min(feather / min(rx, ry), 0.65)
        dx, dy = rx * (1 + fade), ry * (1 + fade)
        x0, x1 = max(0, math.floor(cx - dx)), min(w, math.ceil(cx + dx))
        y0, y1 = max(0, math.floor(cy - dy)), min(h, math.ceil(cy + dy))
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot((xx + 0.5 - cx) / rx, (yy + 0.5 - cy) / ry)
        if fade:
            t = np.clip((1 + fade - distance) / (2 * fade), 0, 1)
            alpha = t * t * (3 - 2 * t)
        else:
            alpha = distance <= 1
        patch = mask[y0:y1, x0:x1]
        np.maximum(patch, alpha, out=patch)
    return torch.from_numpy(mask)


def manual_mask(mask, size, feather):
    """Input masks use output coordinates. Feather zero preserves a supplied soft mask."""
    w, h = size
    alpha = mask.detach().to(device="cpu", dtype=torch.float32)[None, None].clamp(0, 1)
    if not torch.isfinite(alpha).all():
        raise ValueError("The protection mask contains nonfinite values.")
    if alpha.shape[-2:] != (h, w):
        alpha = F.interpolate(alpha, (h, w), mode="bilinear", align_corners=False)
    if feather:
        # Separable tent filter. Replicated borders keep a full white mask white.
        for radius in (feather // 2, (feather + 1) // 2):
            if radius:
                length = radius * 2 + 1
                alpha = F.avg_pool2d(F.pad(alpha, (radius, radius, 0, 0), "replicate"), (1, length), 1)
                alpha = F.avg_pool2d(F.pad(alpha, (0, 0, radius, radius), "replicate"), (length, 1), 1)
    return alpha[0, 0]


def _mask_bounds(alpha):
    mask = alpha.numpy()
    columns = np.flatnonzero(mask.any(axis=0))
    if not len(columns):
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1


def _roi_span(lo, hi, scale, offset, limit):
    # Bicubic grid_sample (align_corners=False, padding_mode="border") reads taps
    # in [floor(coord - 0.5) - 1, floor(coord - 0.5) + 2]. Keep a 2-pixel margin so
    # interior taps never hit the crop boundary while image edges keep border padding.
    c0 = (lo + 0.5 - offset) / scale
    c1 = (hi - 0.5 - offset) / scale
    start = max(0, min(limit - 1, math.floor(c0 - 0.5) - 2))
    stop = min(limit, max(start + 1, math.ceil(c1 - 0.5) + 3))
    return start, stop


def _composite_plan(alpha, source_shape, transform):
    bounds = _mask_bounds(alpha)
    if bounds is None:
        return None
    top, bottom, left, right = bounds
    sh, sw = source_shape
    sx, sy, tx, ty = transform
    identity = (sx, sy, tx, ty) == (1, 1, 0, 0)
    strips = []
    if identity:
        for start in range(top, bottom, 256):
            end = min(start + 256, bottom)
            strips.append((start, end, None, None, None))
        return left, right, None, strips
    sx0, sx1 = _roi_span(left, right, sx, tx, sw)
    xs = ((torch.arange(left, right, dtype=torch.float32) + 0.5 - tx) / sx - sx0) * (2 / (sx1 - sx0)) - 1
    for start in range(top, bottom, 256):
        end = min(start + 256, bottom)
        sy0, sy1 = _roi_span(start, end, sy, ty, sh)
        ys = ((torch.arange(start, end, dtype=torch.float32) + 0.5 - ty) / sy - sy0) * (2 / (sy1 - sy0)) - 1
        grid = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1)[None]
        strips.append((start, end, sy0, sy1, grid))
    return left, right, (sx0, sx1), strips


def composite(destination, source, alpha, transform, *, _plan=None):
    """Sample only covered rows, with bounded scratch space even for a full-frame mask."""
    plan = _composite_plan(alpha, source.shape[:2], transform) if _plan is None else _plan
    if plan is None:
        return
    left, right, x_span, strips = plan
    for start, end, sy0, sy1, grid in strips:
        region = (slice(start, end), slice(left, right))
        if grid is None:
            patch = source[start:end, left:right, :3].detach().to(device="cpu", dtype=torch.float32)
        else:
            sx0, sx1 = x_span
            roi = source[sy0:sy1, sx0:sx1, :3].detach().to(device="cpu", dtype=torch.float32)
            patch = (
                F.grid_sample(
                    roi.movedim(-1, 0)[None],
                    grid,
                    mode="bicubic",
                    padding_mode="border",
                    align_corners=False,
                )[0]
                .movedim(0, -1)
                .clamp_(0, 1)
            )
        destination[region].lerp_(patch, alpha[region].unsqueeze(-1))


def protect(
    draft,
    refined,
    strength=1.0,
    coverage=1.0,
    feather=12,
    framing="preserve",
    download_missing=False,
    mask=None,
):
    import comfy.model_management as mm
    import folder_paths
    from comfy.utils import ProgressBar
    from comfy_api.latest import InputImpl, Types

    source, result = Draft.read(draft, False), Draft.read(refined, False)
    count = source.count
    if result.fps != FPS or len(result.frames) != count:
        raise ValueError(
            f"Expected {count} refined frames at 24 fps to match the draft. "
            f"Got {len(result.frames)} at {float(result.fps):g} fps. Connect the complete H3 output."
        )
    if not 0 <= strength <= 1 or not 0.5 <= coverage <= 2 or not 0 <= feather <= 128:
        raise ValueError("Invalid lip sync strength, coverage or feather radius.")
    if mask is not None:
        if mask.ndim == 2:
            mask = mask[None]
        if mask.ndim != 3 or not min(mask.shape) or len(mask) not in (1, count, len(source.frames)):
            raise ValueError(f"Supply one mask, {count} output masks or {len(source.frames)} draft masks.")

    h, w = result.frames.shape[1:3]
    transform = source_transform(source.frames.shape[1:3][::-1], (w, h), framing)
    indices = [source.source_index(i) for i in range(count)]
    auto = mask is None and strength > 0
    progress = ProgressBar(count * (2 if auto else 1))

    def report(n):
        mm.throw_exception_if_processing_interrupted()
        progress.update_absolute(n)

    tracks = None
    if auto:
        detector = tracking.load_detector(download_missing)
        tracks = tracking.track_mouths(tracking.detections(detector, source.frames, indices, report), count)

    # Output is a new batch. The cached refinement must remain intact for repeated edits.
    preview_scale = min(1, 512 / max(h, w))
    preview_size = (max(1, round(h * preview_scale)), max(1, round(w * preview_scale)))
    preview = torch.zeros(count, *preview_size, dtype=torch.float32, device="cpu")
    frames = result.frames[..., :3]
    if strength and (tracks is None or any(tracks)):
        temp = Path(folder_paths.get_temp_directory())
        temp.mkdir(exist_ok=True, parents=True)
        frames = frame_buffer(count, w, h, temp)
        fixed = fixed_preview = fixed_plan = None
        if mask is not None and len(mask) == 1:
            fixed = manual_mask(mask[0], (w, h), feather)
            if strength != 1:
                fixed = fixed * strength
            fixed_preview = F.interpolate(
                fixed[None, None], preview_size, mode="bilinear", align_corners=False
            )[0, 0]
            fixed_plan = _composite_plan(fixed, source.frames.shape[1:3], transform)
        for i, index in enumerate(indices):
            report(count * int(auto) + i)
            frames[i].copy_(result.frames[i, ..., :3])
            if tracks is not None:
                if not tracks[i]:
                    continue
                alpha = mouth_mask(tracks[i], (w, h), transform, coverage, feather)
                if strength != 1:
                    alpha = alpha * strength
                preview[i].copy_(
                    F.interpolate(alpha[None, None], preview_size, mode="bilinear", align_corners=False)[0, 0]
                )
                composite(frames[i], source.frames[index], alpha, transform)
            elif fixed is not None:
                preview[i].copy_(fixed_preview)
                if fixed_plan is not None:
                    composite(frames[i], source.frames[index], fixed, transform, _plan=fixed_plan)
            else:
                slot = i if len(mask) == count else index
                alpha = manual_mask(mask[slot], (w, h), feather)
                if strength != 1:
                    alpha = alpha * strength
                preview[i].copy_(
                    F.interpolate(alpha[None, None], preview_size, mode="bilinear", align_corners=False)[0, 0]
                )
                composite(frames[i], source.frames[index], alpha, transform)
    report(count * (2 if auto else 1))
    audio = result.audio if result.audio is not None else source.audio
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=frames, audio=audio, frame_rate=Fraction(FPS))
    )
    return video, frames, preview
