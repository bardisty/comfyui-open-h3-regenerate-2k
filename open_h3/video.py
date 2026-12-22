"""Resample once on a global clock and stitch overlapping H3 passes."""

import math
import mmap
import shutil
import tempfile
from dataclasses import dataclass
from fractions import Fraction

import torch
import torch.nn.functional as F

FPS = 24
WINDOW = 124
MAX_SINGLE = 15 * FPS
STRIDE = 120
BLEND = 12
MEMORY_LIMIT = 4 * 1024**3
IC_FRAMES = 113


def output_count(frames, fps, ic):
    if frames < 1 or fps <= 0:
        raise ValueError("Supply a nonempty video with a positive frame rate.")
    count = max(1, round(frames * FPS / fps))
    if ic and count < IC_FRAMES:
        raise ValueError(
            f"Got {count} frames at 24 fps. IC needs at least {IC_FRAMES} frames. "
            "For a shorter shot, use Open H3 Regenerate 2K with the FL2VA base."
        )
    return count


def temporary_bytes(count, length, output, target, guide=False):
    """Output stitching and motion encoding use frame_buffer at different stages."""
    rgb = count * math.prod(output) * 12 if count > length else 0
    motion = length * math.prod(target) * 12 if guide else 0
    peak = max(rgb, motion)
    return peak if peak >= MEMORY_LIMIT else 0


def fit_size(source, bounds):
    """Fit the whole source into the preset, rounding to even video dimensions."""
    sw, sh = source
    bw, bh = bounds
    if sh > sw:
        bw, bh = bh, bw
    if sw * bh >= sh * bw:
        return bw, max(2, 2 * round(sh * bw / (2 * sw)))
    return max(2, 2 * round(sw * bh / (2 * sh))), bh


def canvas(size):
    """The VAE divides by 16 and H3 packs 2x2 latent patches."""
    return tuple((edge + 31) // 32 * 32 for edge in size)


def restore_size(frames, width, height):
    """Rescale the entire aligned canvas in small batches, reusing the VAE output storage."""
    result = frames[:, :height, :width]
    if frames.shape == result.shape:
        return frames
    for start in range(0, len(frames), 4):
        rows = slice(start, start + 4)
        resized = F.interpolate(
            frames[rows].movedim(-1, 1).float(),
            (height, width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        result[rows].copy_(resized.movedim(1, -1))
    return result


def aligned_frames(count):
    """Pad upwards to the next native H3 length. Never trim a real frame."""
    return count + (5 - count) % 17


def latent_length(frames):
    return (frames - 5) // 17 * 5 + 2


def is_standard_h3_vae(vae):
    """True when vae uses ComfyUI's standard 17-frame causal/chunked MiniMax H3 video VAE."""
    fsm = getattr(vae, "first_stage_model", None)
    return (
        fsm is not None
        and not getattr(fsm, "noncausal", False)
        and getattr(fsm, "clip_length", None) == 17
        and getattr(fsm, "token_drop", None) == 3
        and getattr(fsm, "vae_ratio_t", None) == 4
        and getattr(fsm, "tokens_chunk_size", None) == 5
        and getattr(fsm, "token_overlap", None) == 2
        and getattr(fsm, "frame_overlap", None) == 5
    )


def encode_video(vae, pixels, real_frames):
    """Encode padded video frames, deduplicating identical static 17-frame tail chunks."""
    length = len(pixels)
    if not is_standard_h3_vae(vae) or real_frames >= length or length % 17 != 5:
        return vae.encode(pixels)
    total_chunks = math.ceil(length / 17)
    c_const = math.ceil(max(0, real_frames - 1) / 17)
    if c_const + 2 >= total_chunks:
        return vae.encode(pixels)
    sub = vae.encode(pixels[: (c_const + 1) * 17 + 1])
    repeat = total_chunks - c_const - 2
    static = sub[:, :, 5 * c_const : 5 * (c_const + 1)]
    return torch.cat(
        [sub[:, :, : 5 * (c_const + 1)], static.repeat(1, 1, repeat, 1, 1), sub[:, :, -2:]],
        dim=2,
    )


def video_length(tokens):
    if tokens < 2 or tokens % 5 != 2:
        raise ValueError("Expected an H3 video latent with 5k + 2 temporal samples.")
    return (tokens - 2) // 5 * 17 + 5


def pass_length(count, mode, target, reference, available, ram):
    if count <= WINDOW or mode == "windows":
        return WINDOW
    if count > MAX_SINGLE:
        if mode == "single pass":
            raise ValueError("Single pass supports up to 15 seconds at 24 fps. Use auto or windows.")
        return WINDOW
    length = aligned_frames(count)
    if mode == "single pass":
        return length
    # Each packed token covers 32 x 32 pixels. Budget the transformer's
    # workspace plus room for offloaded layers and the allocator. Account
    # separately for the whole RGB decode and scratch space in host RAM.
    pixels = math.prod(target)
    tokens = latent_length(length) * (pixels + (math.prod(reference) if reference else 0)) // 1024
    vram_needed = (3 << 30) + tokens * 90_000
    ram_needed = (2 << 30) + length * pixels * 12
    return length if available >= vram_needed and ram >= ram_needed else WINDOW


def window_count(count):
    """Count passes without listing them. A damaged frame rate can imply billions."""
    return 1 + max(0, -((WINDOW - count) // STRIDE))


def window_starts(count):
    """Spread full windows evenly so the tail always has real context."""
    if count <= WINDOW:
        return [0]
    span = count - WINDOW
    gaps = window_count(count) - 1
    return [round(i * span / gaps) for i in range(gaps + 1)]


@dataclass
class Draft:
    frames: torch.Tensor
    fps: Fraction
    count: int
    audio: dict | None

    @classmethod
    def read(cls, source, ic):
        if isinstance(source, torch.Tensor):
            frames, audio, fps = source, None, Fraction(FPS)
        else:
            components = source.get_components()
            frames, audio, fps = components.images, components.audio, Fraction(components.frame_rate)
        if frames.ndim != 4 or frames.shape[-1] < 3 or min(frames.shape[:3]) < 1 or fps <= 0:
            raise ValueError("Supply a video or a nonempty RGB frame batch.")
        count = output_count(len(frames), fps, ic)
        if audio is not None:
            end = round(count * audio["sample_rate"] / FPS)
            audio = {**audio, "waveform": audio["waveform"][..., :end]}
        return cls(frames, fps, count, audio)

    @property
    def portrait(self):
        return self.frames.shape[1] > self.frames.shape[2]

    def source_index(self, index):
        """Map an absolute 24 fps output index to its source frame."""
        return int(index * self.fps / FPS)

    def window(self, start, size, length=WINDOW, *, preserve=False, out=None):
        w, h = size
        sh, sw = self.frames.shape[1:3]
        scale = max(h / sh, w / sw)
        # Preserve mode maps the entire image onto the aligned H3 grid.
        # The small rounding difference is removed after the final decode.
        rh, rw = (h, w) if preserve else (round(sh * scale), round(sw * scale))
        y, x = (rh - h) // 2, (rw - w) // 2
        if out is None:
            out = torch.empty(length, h, w, 3, device="cpu", dtype=torch.float32)
        n = min(length, self.count - start)
        resize = (sw, sh) != size
        antialias = rh < sh or rw < sw
        direct_rate = self.fps == FPS
        for offset in range(0, n, 8):
            end = min(offset + 8, n)
            unique_map = None
            if direct_rate:
                src = self.frames[start + offset : start + end, ..., :3]
            else:
                # Use absolute indices even for fractional source rates. Overlapping
                # passes must see exactly the same input image at a given time.
                indices = [self.source_index(start + i) for i in range(offset, end)]
                if resize:
                    unique = list(dict.fromkeys(indices))
                    if len(unique) < len(indices):
                        pos = {idx: j for j, idx in enumerate(unique)}
                        unique_map = [pos[idx] for idx in indices]
                        src = self.frames[unique, ..., :3]
                    else:
                        src = self.frames[indices, ..., :3]
                else:
                    src = self.frames[indices, ..., :3]
            if resize:
                chunk = F.interpolate(
                    src.float().movedim(-1, 1).contiguous(),
                    (rh, rw),
                    mode="bilinear",
                    align_corners=False,
                    antialias=antialias,
                ).movedim(1, -1)[:, y : y + h, x : x + w]
                chunk.clamp_(0, 1)
                if unique_map is not None:
                    chunk = chunk[unique_map]
                out[offset:end].copy_(chunk)
            else:
                out[offset:end].copy_(src[:, y : y + h, x : x + w]).clamp_(0, 1)
        if n < length:
            out[n:] = out[n - 1 : n]
        return out


def frame_buffer(count, width, height, temp_dir):
    """Keep large RGB outputs pageable without retaining every VAE decode."""
    shape = (count, height, width, 3)
    size = math.prod(shape) * 4
    if size < MEMORY_LIMIT:
        return torch.empty(shape, device="cpu", dtype=torch.float32)
    if shutil.disk_usage(temp_dir).free < size:
        raise OSError(f"Open H3 needs {size / 1e9:.1f} GB free in {temp_dir} for the output frame batch.")
    # torch.frombuffer retains the mapping for the lifetime of the storage,
    # including views held by ComfyUI's execution cache.
    with tempfile.TemporaryFile(dir=temp_dir) as backing:
        backing.truncate(size)
        mapping = mmap.mmap(backing.fileno(), size)
    return torch.frombuffer(mapping, dtype=torch.float32).view(shape)


def overlap_plan(start, previous_end):
    """Return (left_offset, blend_frames) inside the incoming window."""
    overlap = max(0, previous_end - start)
    blend = min(BLEND, overlap)
    # Match parity so both passes contribute equally around the midpoint.
    blend -= (overlap - blend) % 2
    return (overlap - blend) // 2, blend


def window_range(starts, index, length, count):
    """Return local [lo, hi) frame indices of pass `index` that survive stitching."""
    start = starts[index]
    this_end = min(start + length, count)
    lo = 0 if index == 0 else overlap_plan(start, min(starts[index - 1] + length, count))[0]
    if index + 1 < len(starts):
        next_start = starts[index + 1]
        next_left, next_blend = overlap_plan(next_start, this_end)
        hi = min(this_end, next_start + next_left + next_blend) - start
    else:
        hi = this_end - start
    return lo, hi


def stitch(output, frames, start, previous_end, *, frame_offset=0, window_end=None):
    """Crossfade matching timestamps near the middle of the shared context."""
    full_end = min(
        start + (len(frames) + frame_offset if window_end is None else window_end - start), len(output)
    )
    write_end = min(start + frame_offset + len(frames), full_end)
    left, blend = overlap_plan(start, previous_end)
    for i in range(blend):
        weight = 0.5 - 0.5 * math.cos(math.pi * (i + 1) / (blend + 1))
        output[start + left + i].lerp_(frames[left + i - frame_offset].to(output), weight)
    cut = left + blend
    if write_end > start + cut:
        output[start + cut : write_end].copy_(frames[cut - frame_offset : write_end - start - frame_offset])
    return full_end
