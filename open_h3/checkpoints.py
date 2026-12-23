"""Recover a sampled H3 clip and its audio without loading the transformer."""

import json
import logging
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from .video import FPS, MAX_SINGLE, WINDOW, aligned_frames, video_length

FORMAT = "open_h3_v1"


def directory():
    import folder_paths

    return Path(folder_paths.get_output_directory()) / "open_h3_latents"


def filenames():
    return sorted((p.name for p in directory().glob("*.safetensors") if p.is_file()), reverse=True)


def latest():
    """Go by modification time. A renamed file no longer sorts by date."""
    files = [p for p in directory().glob("*.safetensors") if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime_ns, default=None)


def layout(latent):
    z = latent["samples"]
    if (
        not isinstance(z, torch.Tensor)
        or z.ndim != 5
        or z.shape[1] != 24
        or not z.is_floating_point()
        or not z.shape[0]
        or not min(z.shape[3:])
        or not all(d % 2 == 0 for d in z.shape[3:])
    ):
        raise ValueError("Expected H3 video samples [passes, 24, time, height, width].")
    length = video_length(z.shape[2])
    starts = latent.get("open_h3_window_starts", [0])
    count = latent.get("open_h3_frame_count", length)
    crop = latent.get("open_h3_crop", [z.shape[-1] * 16, z.shape[-2] * 16])
    if (
        type(count) is not int
        or not 0 < count <= z.shape[0] * length
        or length > aligned_frames(MAX_SINGLE)
        or not isinstance(starts, list)
        or len(starts) != z.shape[0]
        or any(type(i) is not int for i in starts)
        or starts[0] != 0
        or not starts[-1] < count <= starts[-1] + length
        or (len(starts) > 1 and length != WINDOW)
        or not all(0 < after - before < WINDOW for before, after in pairwise(starts))
        or not isinstance(crop, list)
        or len(crop) != 2
        or any(
            type(v) is not int or not 0 < v <= edge * 16
            for v, edge in zip(crop, z.shape[-1:-3:-1], strict=True)
        )
    ):
        raise ValueError("Invalid H3 frame count, window positions or crop dimensions.")
    return length, starts, count, crop


def save(latent):
    _, starts, count, crop = layout(latent)
    data = {"samples": latent["samples"].detach().cpu().contiguous()}
    meta = dict(starts=starts, count=count, crop=crop, fps=FPS)
    if latent.get("open_h3_resize"):
        meta["resize"] = True
    if (audio := latent.get("open_h3_audio")) is not None:
        meta["rate"] = int(audio["sample_rate"])
        data["waveform"] = audio["waveform"].detach().cpu().contiguous()
    root = directory()
    root.mkdir(parents=True, exist_ok=True)
    clip = f"{crop[0]}x{crop[1]}_{max(1, round(count / FPS))}s"
    path = root / f"h3_{datetime.now():%Y%m%d_%H%M%S}_{clip}_{uuid4().hex[:10]}.safetensors"
    part = path.with_suffix(".part")
    try:
        save_file(data, part, metadata={FORMAT: json.dumps(meta)})
        part.replace(path)
    except SafetensorError as exc:
        raise OSError(f"Could not save {path}. Check disk space and output permissions.") from exc
    finally:
        part.unlink(missing_ok=True)
    logging.info("Open H3 recovery checkpoint %s", path)
    return path


def load(name):
    root = directory().resolve()
    # Reject paths before resolve(). On Windows, resolving a UNC name contacts its server.
    plain = Path(name).name == name and Path(name).suffix == ".safetensors"
    path = (root / name).resolve() if plain else None
    if path is None or path.parent != root or name != path.name or not path.is_file():
        raise ValueError(
            "Select a saved Open H3 checkpoint. Refresh ComfyUI's node definitions after saving."
        )
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        if FORMAT not in metadata:
            raise ValueError("Select a checkpoint saved by Open H3 Regenerate.")
        meta = json.loads(metadata[FORMAT])
        if meta.get("fps") != FPS:
            raise ValueError("Expected a 24 fps Open H3 checkpoint.")
        latent = {
            "samples": file.get_tensor("samples"),
            "open_h3_window_starts": meta["starts"],
            "open_h3_frame_count": meta["count"],
            "open_h3_crop": meta["crop"],
        }
        if meta.get("resize") is True:
            latent["open_h3_resize"] = True
        layout(latent)
        if "rate" in meta:
            wave = file.get_tensor("waveform")
            if wave.ndim != 3 or type(meta["rate"]) is not int or meta["rate"] <= 0:
                raise ValueError("Invalid audio in Open H3 checkpoint.")
            latent["open_h3_audio"] = {"waveform": wave, "sample_rate": meta["rate"]}
    return latent
