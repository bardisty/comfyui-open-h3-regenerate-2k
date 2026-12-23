"""Decode complete H3 passes and restore the original clip layout."""

import logging
import math
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from . import checkpoints, weights
from .progress import stage
from .video import (
    FPS,
    frame_buffer,
    is_standard_h3_vae,
    latent_length,
    restore_size,
    stitch,
    window_range,
)

DECODERS = ("standard", "auto", "fast")


def available_memory(device):
    import comfy.model_management as mm

    # Weights managed by ComfyUI can be evicted before the next stage.
    reclaimable = sum(
        m.loaded_size() for m in mm.loaded_models() if m is not None and m.load_device == device
    )
    return min(mm.get_total_memory(device), mm.get_free_memory(device) + reclaimable)


def _file_progress():
    import comfy.model_management as mm
    from comfy.utils import ProgressBar

    bar = ProgressBar(100)

    def report(done, total):
        mm.throw_exception_if_processing_interrupted()
        bar.update_absolute(100 * done // total)

    return report


@lru_cache(maxsize=8)
def _verify_decoder(path, file_identity):
    # Remember a bad file without retaining its traceback. A read error or
    # cancellation must still be retried. Explicit setup verification bypasses this.
    try:
        weights.file_status("fast_vae", path, verify=True, notify=stage, progress=_file_progress())
    except weights.ChecksumMismatch as exc:
        return str(exc)
    return None


def _load_decoder(mode, download_missing, path):
    import folder_paths
    import nodes

    roots = [Path(p) for p in folder_paths.get_folder_paths("vae")]
    if path is None:
        found, missing = weights.locate(["fast_vae"], {"vae": roots}, weights.model_filenames)
        path = (found or missing)["fast_vae"]
    if not path.is_file():
        if mode == "auto":
            stage("No fast decoder installed. Using the connected VAE.")
            return None
        if not download_missing:
            raise FileNotFoundError(
                "Install the fast decoder with Download Open H3 Models, enable download_missing, "
                "or choose the standard decoder."
            )
        weights.install({"fast_vae": path}, _file_progress(), notify=stage)
    else:
        info = path.stat()
        identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
        error = _verify_decoder(path, identity)
        if error:
            raise weights.ChecksumMismatch(error)
    name = next(str(path.relative_to(root)) for root in roots if path.is_relative_to(root))
    fast = nodes.VAELoader().load_vae(name)[0]
    if not getattr(fast.first_stage_model, "noncausal", False):
        raise ValueError("Fast decode needs ComfyUI with native Sol-H3-VAE support and a 24-layer decoder.")
    logging.info("Open H3 loaded fast decoder %s", name)
    return fast


def _fallback(mode, exc):
    import comfy.model_management as mm

    if mode != "auto":
        mm.raise_non_oom(exc)
    stage(f"Fast decoder unavailable ({exc}). Using the connected VAE.", level=logging.WARNING)


def prepare_decoder(mode, download_missing, *, path=None):
    """Resolve and load once, before an expensive combined render starts."""
    if mode == "standard":
        return None
    stage("Checking fast decoder")
    try:
        return _load_decoder(mode, download_missing, path)
    except Exception as exc:
        _fallback(mode, exc)
        return None


def _fits_memory(fast, shape, *, before_sampling=False):
    import comfy.model_management as mm

    needed = fast.model_size() + fast.memory_used_decode(shape, fast.vae_dtype) + (1 << 30)
    budget = mm.get_total_memory(fast.device) if before_sampling else available_memory(fast.device)
    if needed > budget:
        kind = "total" if before_sampling else "available"
        stage(
            f"Fast decoder needs about {needed / 2**30:.1f} GiB, {budget / 2**30:.1f} GiB {kind}. "
            "Using the connected VAE.",
            level=logging.WARNING,
        )
        return False
    # Dynamic VRAM can otherwise keep transformer weights mapped while the
    # non-tiled decoder allocates the entire clip's residual stream.
    if not before_sampling:
        mm.free_memory(needed, fast.device)
    return True


def check_decoder_memory(fast, mode, shape, *, before_sampling=False):
    """Check device capacity before sampling and reclaimable memory just before decode."""
    if fast is not None:
        try:
            if _fits_memory(fast, shape, before_sampling=before_sampling):
                return fast
        except Exception as exc:
            _fallback(mode, exc)
    return None


def _decode_pass(vae, samples, minimum, height, width):
    frames = vae.decode(samples)
    if frames.ndim == 5:
        frames = frames[0]
    if len(frames) < minimum or tuple(frames.shape[1:]) != (height, width, 3):
        raise ValueError(f"Unexpected H3 decoder output {tuple(frames.shape)}.")
    return frames


@contextmanager
def _tile_progress(vae, shape, done, report):
    """Report each tile of a standard decode. One pass at 2K can take over a minute."""
    network = getattr(vae, "first_stage_model", None)
    split = getattr(network, "split_tiles", None)
    if report is None or split is None or not is_standard_h3_vae(vae):
        yield
        return
    tokens, height, width = shape[-3:]
    chunks = max(1, (tokens - 2) // 5)  # ComfyUI pads the shortest latent to one chunk.
    total = chunks * len(split(height * 16)[0]) * len(split(width * 16)[0])
    count = 0

    def tile_done(_module, _inputs, output):
        nonlocal count
        count += len(output)
        # ComfyUI starts the pass over if it runs out of memory, so the count can exceed the total.
        report(done + min(1, count / total))

    hook = network.decoder.register_forward_hook(tile_done)
    try:
        yield
    finally:
        hook.remove()


def _standard_decode_slice(vae, z, length, count, lo, hi):
    """Return (latent_slice, frame_offset, minimum_frames) for standard H3 VAE chunked decode."""
    if not is_standard_h3_vae(vae) or z.shape[2] != latent_length(length):
        return z, 0, min(count, length)
    # Chunk c reads latent tokens [5c : 5c + 7] and emits frames [17c : 17(c+1))
    # whose first 5 frames blend with chunk c - 1 (when c > 0). Skipping front
    # chunks with 17c + 5 <= lo and tail chunks past ceil(hi / 17) is bit-exact.
    first_chunk = max(0, (lo - 5) // 17)
    t_start = 5 * first_chunk
    frame_offset = 17 * first_chunk
    if hi > 17 * ((z.shape[2] - 2) // 5):
        t_end = z.shape[2]
    else:
        t_end = min(z.shape[2], 5 * math.ceil(hi / 17) + 2)
    return z[:, :, t_start:t_end], frame_offset, hi - frame_offset


def joined_frames(count, width, height):
    """Create the frame batch that the decoded windows are joined in."""
    import folder_paths

    temp = Path(folder_paths.get_temp_directory())
    temp.mkdir(exist_ok=True, parents=True)
    return frame_buffer(count, width, height, temp)


def decode(latent, vae, decoder="standard", download_missing=False, report=None, *, fast=None, frames=None):
    import comfy.model_management as mm
    from comfy_api.latest import InputImpl, Types

    length, starts, count, (out_w, out_h) = checkpoints.layout(latent)
    samples = latent["samples"]
    h, w = samples.shape[-2] * 16, samples.shape[-1] * 16
    top, left = (h - out_h) // 2, (w - out_w) // 2
    if len(starts) > 1 and frames is None:
        frames = joined_frames(count, out_w, out_h)
    if fast is None and decoder != "standard":
        fast = prepare_decoder(decoder, download_missing)
    fast = check_decoder_memory(fast, decoder, samples[:1].shape)
    end = 0
    for i, start in enumerate(starts):
        mm.throw_exception_if_processing_interrupted()
        z = samples[i : i + 1]
        lo, hi = window_range(starts, i, length, count)
        frame_offset = 0
        prefix = f"Pass {i + 1}/{len(starts)}   "
        if fast is not None:
            stage(prefix + "Decoding video with fast VAE")
            try:
                decoded = _decode_pass(fast, z, min(count, length), h, w)
            except Exception as exc:
                _fallback(decoder, exc)
                fast = None
            if fast is None:
                mm.soft_empty_cache()
        if fast is None:
            stage(prefix + "Decoding video with standard VAE")
            z_sub, frame_offset, minimum = _standard_decode_slice(vae, z, length, count, lo, hi)
            with _tile_progress(vae, z_sub.shape, i, report):
                decoded = _decode_pass(vae, z_sub, minimum, h, w)
        decoded = decoded[lo - frame_offset : hi - frame_offset]
        if latent.get("open_h3_resize"):
            decoded = restore_size(decoded, out_w, out_h)
        else:
            decoded = decoded[:, top : top + out_h, left : left + out_w]
        if len(starts) == 1:
            frames = decoded
        else:
            stage(prefix + "Joining video windows")
            end = stitch(frames, decoded, start, end, frame_offset=lo, window_end=min(start + length, count))
        del decoded
        if report:
            report(i + 1)
    video = InputImpl.VideoFromComponents(
        Types.VideoComponents(images=frames, audio=latent.get("open_h3_audio"), frame_rate=Fraction(FPS))
    )
    return video, frames
