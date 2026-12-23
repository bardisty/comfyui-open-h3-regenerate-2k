"""Resample once on a global clock and stitch overlapping H3 passes."""

import logging
import math
import mmap
import os
import shutil
import tempfile
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import pairwise

import torch
import torch.nn.functional as F

from .progress import stage

FPS = 24
WINDOW = 124
MAX_SINGLE = 15 * FPS
CHUNK = 17  # H3's VAE turns every 17 frames into 5 latent frames.
STRIDE = 7 * CHUNK
BLEND = 12
MEMORY_LIMIT = 4 * 1024**3
PART_BYTES = 4 * 1024**3
FREE_SPACE = "Free some space, or start ComfyUI with --temp-directory on another drive."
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
    """Spread windows evenly on the VAE's grid, so that they share latent frames where they overlap.

    The last one can end up to 16 frames after the clip, which is padded like a short clip.
    """
    if count <= WINDOW:
        return [0]
    chunks = math.ceil((count - WINDOW) / CHUNK)
    gaps = window_count(count) - 1
    return [round(i * chunks / gaps) * CHUNK for i in range(gaps + 1)]


def shared_latents(start, next_start):
    """Count the latent frames at the end of one window that are also the start of the next."""
    return latent_length(WINDOW) - (next_start - start) // CHUNK * 5


def source_bytes(count, size):
    """ComfyUI decodes to 32-bit RGB at the source's own resolution."""
    return count * math.prod(size) * 12


def part_count(source, size, free):
    """Read a file in parts once it would take over half the free system RAM."""
    from comfy_api.latest import InputImpl

    if size <= free // 2 or not isinstance(source, InputImpl.VideoFromFile):
        return 1
    import av

    with av.open(source.get_stream_source(), mode="r") as container:
        # MP4, MOV, MKV and WebM have an index. Others, such as MPEG-TS, can seek to the wrong frame.
        if not {"mp4", "matroska"} & set(container.format.name.split(",")):
            return 1
    return math.ceil(size / max(1, min(PART_BYTES, free // 4)))


def safe_cut(cut, keyframes):
    """Move a cut that falls between a keyframe's decode and display times to its display time.

    MP4 seeks by decode time. From there it would start at that keyframe and lose the frames shown just before it.
    """
    for decoded, displayed in keyframes:
        if decoded <= cut < displayed:
            cut = displayed
    return cut


def _thumbnails(video, first, last, keyframes=None):
    """Return the timestamp and a small gray copy of each frame ComfyUI would return for this range."""
    import av
    import comfy.model_management as mm

    frames = []
    with av.open(video.get_stream_source(), mode="r") as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if first:
            container.seek(first, stream=stream)
        for packet in container.demux(stream):
            mm.throw_exception_if_processing_interrupted()
            if keyframes is not None and packet.is_keyframe and None not in (packet.dts, packet.pts):
                keyframes.append((packet.dts, packet.pts))
            try:
                decoded = packet.decode()
            except av.error.InvalidDataError:
                continue  # ComfyUI skips damaged packets too.
            for frame in decoded:
                if frame.pts is None or frame.pts < first:
                    continue
                if frame.pts >= last:
                    return frames
                small = frame.reformat(width=64, height=64, format="gray").to_ndarray()
                frames.append((frame.pts, small.astype("int16")))
    return frames


def split_times(video, length):
    """Split a clip into parts of about length frames.

    Return where each part starts, in seconds, then where the last one ends (None for the end of the file).
    Every part decodes to the same frames as the whole clip. Some files have few places where that works or
    none, such as H.264 with intra refresh and some joined clips. They get fewer and larger parts.
    """
    import av

    with av.open(video.get_stream_source(), mode="r") as container:
        tick = float(container.streams.video[0].time_base)
    start, duration = video.get_active_trim_window()
    first = int(start / tick)
    last = int((start + duration) / tick) if duration else math.inf
    keyframes = []
    whole = _thumbnails(video, first, last, keyframes)
    keyframes.sort()
    shown = sorted(pts for pts, _ in whole)
    wanted = {safe_cut(shown[i], keyframes) for i in range(length, len(shown), length)}

    def in_order(cut):
        # Joined clips can show frames out of order. Every frame before a cut has to come before every one after it.
        return all(pts < cut for pts, _ in whole[: bisect_left(shown, cut)])

    @cache
    def clean(start, end):
        part = _thumbnails(video, start, end)
        expected = [frame for frame in whole if start <= frame[0] < end]
        return len(part) == len(expected) and all(
            pts == other and abs(small - copy).max() <= 2
            for (pts, small), (other, copy) in zip(part, expected, strict=True)
        )

    cuts = sorted(cut for cut in wanted if first < cut < last and in_order(cut))
    # Dropping a cut joins two parts, so check until every part that's left is clean. The first one starts like
    # the whole clip does.
    while dirty := {
        start for start, end in zip(cuts, [*cuts, last][1:], strict=True) if not clean(start, end)
    }:
        cuts = [cut for cut in cuts if cut not in dirty]
    ends = [bisect_left(shown, cut) for cut in [*cuts, math.inf]]
    largest = max(end - begin for begin, end in pairwise([0, *ends]))
    if wanted and not cuts:
        stage("This file can't be split cleanly. Reading all of it into memory.", level=logging.WARNING)
    # There's room for a part twice as long, which is what one dropped cut makes.
    elif largest > 2.5 * length:
        stage("This file only splits into a few large parts, which take more memory.", level=logging.WARNING)
    # Halfway between two timestamps, rounding can't drop a frame or repeat it in the next part.
    return [start, *((cut + 0.5) * tick for cut in cuts), (last + 0.5) * tick if duration else None]


class FileFrames:
    """Frames of a long file, decoded a few seconds at a time by ComfyUI. Index it like a frame batch."""

    ndim = 4

    def __init__(self, video, count, edges):
        self.video = video
        self.count = count
        self.edges = edges
        self.starts = [0]  # First frame of each part read so far, then of the next one.
        self.first, self.part = 0, None
        self.shape = (count, *self._frame(0).shape) if count else (0, 0, 0, 3)

    def __len__(self):
        return self.count

    def __getitem__(self, key):
        rows, *rest = key
        if isinstance(rows, slice):
            rows = range(*rows.indices(len(self)))
        return torch.stack([self._frame(int(i))[tuple(rest)] for i in rows])

    def _frame(self, index):
        while self.part is None or not self.first <= index < self.first + len(self.part):
            self._read(bisect_right(self.starts, index) - 1)
        return self.part[index - self.first].clone()

    def _read(self, number):
        from comfy_api.latest import InputImpl

        self.part = None  # Free the last part before decoding the next one.
        start, end = self.edges[number : number + 2]
        clip = InputImpl.VideoFromFile(
            self.video.get_stream_source(),
            start_time=start,
            duration=0 if end is None else end - start,
            crop=self.video.get_active_crop_rect(),
        )
        self.first, self.part = self.starts[number], clip.get_components().images
        if number == len(self.starts) - 1:
            self.starts.append(self.first + len(self.part))
        if len(self.starts) == len(self.edges) and self.starts[-1] != self.count:
            raise ValueError(
                "Can't read this long video in parts. Re-encode it, or trim it to a shorter clip."
            )


def read_video(source):
    """Return frames, audio and frame rate. Leave a file on disk if it would use most of the free RAM."""
    import comfy.model_management as mm
    from comfy_api.latest import InputImpl

    if isinstance(source, InputImpl.VideoFromFile):
        free = mm.get_free_memory(torch.device("cpu"))
        try:
            size = source.get_dimensions()
            count = math.ceil(source.get_duration() * source.get_frame_rate())
        except (ValueError, OSError):
            count = 0  # Metadata only decides how to read the clip. ComfyUI may still decode it.
        if count > 0 and (parts := part_count(source, source_bytes(count, size), free)) > 1:
            stage("Checking where this long clip can be split")
            edges = split_times(source, math.ceil(count / parts))
            if len(edges) > 2:
                stage("Counting frames and reading the soundtrack")
                # ComfyUI crops each frame before storing it. A 2 x 2 corner, its smallest crop, keeps
                # the exact frame count, rate and audio.
                probe = source.as_cropped(0, 0, 2, 2).get_components()
                return FileFrames(source, len(probe.images), edges), probe.audio, probe.frame_rate
    components = source.get_components()
    return components.images, components.audio, components.frame_rate


@dataclass
class Draft:
    frames: torch.Tensor | FileFrames
    fps: Fraction
    count: int
    audio: dict | None

    @classmethod
    def read(cls, source, ic):
        if isinstance(source, torch.Tensor):
            frames, audio, fps = source, None, Fraction(FPS)
        else:
            frames, audio, fps = read_video(source)
            fps = Fraction(fps)
        if frames.ndim != 4 or frames.shape[-1] < 3 or min(frames.shape[:3]) < 1 or fps <= 0:
            raise ValueError("Supply a video or a nonempty RGB frame batch.")
        count = output_count(len(frames), fps, ic)
        if audio is not None:
            end = round(count * audio["sample_rate"] / FPS)
            audio = {**audio, "waveform": audio["waveform"][..., :end]}
        return cls(frames, fps, count, audio)

    def release(self, *, retry):
        """Free the decoded source before sampling. A retry can only read a file again if it's in parts."""
        if isinstance(self.frames, FileFrames):
            self.frames.part = None
        elif not retry:
            self.frames = None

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
        raise OSError(f"Open H3 needs {size / 1e9:.1f} GB free in {temp_dir} for the frames. {FREE_SPACE}")
    # torch.frombuffer retains the mapping for the lifetime of the storage,
    # including views held by ComfyUI's execution cache.
    with tempfile.TemporaryFile(dir=temp_dir) as backing:
        if hasattr(os, "posix_fallocate"):
            # On Linux, truncate() claims no space, and running out while writing the mapping crashes ComfyUI.
            os.posix_fallocate(backing.fileno(), 0, size)
        else:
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
