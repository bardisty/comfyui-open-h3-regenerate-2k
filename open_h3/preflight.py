"""Plan a render from displayed frames and installed files, without loading weights."""

from fractions import Fraction
from itertools import chain
from pathlib import Path

import torch

from . import pipeline, weights
from .progress import stage
from .video import (
    FPS,
    MAX_SINGLE,
    WINDOW,
    output_count,
    part_count,
    source_bytes,
    temporary_bytes,
    window_count,
)


def model_roots(keys):
    import folder_paths

    categories = {weights.ASSETS[key].category for key in keys}
    return {k: [Path(p) for p in folder_paths.get_folder_paths(k)] for k in categories}


def _check_color_conversion(frame, number, checked):
    """Probe each YUV profile once. Corrupt color metadata can survive decoding."""
    fmt = frame.format.name
    if not fmt.startswith("yuv"):
        return
    colors = (fmt, frame.colorspace, frame.color_range, frame.color_primaries, frame.color_trc)
    if colors in checked:
        return
    try:
        target = "rgb24" if fmt.startswith("yuvj") else "gbrpf32le"
        frame.reformat(width=32, height=32, format=target)
    except (ValueError, OSError) as exc:
        raise ValueError(
            f"Cannot convert frame {number} to RGB. Re-encode the source video and retry."
        ) from exc
    checked.add(colors)


def _scan(container, video, start, duration, check_interrupted):
    """Count displayed frames and check for audio samples inside the same trim."""
    import av

    # VideoFromFile uses the last audio track with an available decoder.
    audio = next((s for s in reversed(container.streams.audio) if s.codec_context is not None), None)
    streams = [video]
    if audio is not None:
        streams.append(audio)
        resampler = av.AudioResampler(format="fltp")
    first_pts = int(start / video.time_base)
    end_pts = int((start + duration) / video.time_base) if duration else None
    if first_pts:
        container.seek(first_pts, stream=video)

    # Container frame counts can include hidden MP4 edit-list preroll.
    first = None
    count = 0
    checked_colors: set[tuple[str, int, int, int, int]] = set()
    has_audio = video_done = False
    audio_done = audio is None
    for index, packet in enumerate(container.demux(*streams)):
        if video_done and audio_done:
            break
        if check_interrupted and index % 24 == 0:
            check_interrupted()
        if packet.stream.type == "audio":
            if audio is None or audio_done:
                continue
            # Match ComfyUI's sample offset without retaining a waveform. Audio
            # errors propagate, while damaged video packets below are skipped.
            for frame in chain.from_iterable(map(resampler.resample, packet.decode())):
                if duration and frame.time is not None and frame.time > start + duration:
                    audio_done = True
                    break
                if not has_audio and frame.pts is not None:
                    offset = int((start - frame.pts * audio.time_base) * audio.sample_rate)
                    has_audio = offset < frame.samples
            continue
        if video_done:
            continue
        try:
            frames = packet.decode()
        except av.error.InvalidDataError:
            continue
        for frame in frames:
            if frame.pts is not None:
                if frame.pts < first_pts:
                    continue
                if end_pts is not None and frame.pts >= end_pts:
                    video_done = True
                    break
            _check_color_conversion(frame, count + 1, checked_colors)
            if first is None:
                first = frame
            count += 1
    if first is None:
        raise ValueError("No video frames found in the selected range.")
    return first, count, "yes" if has_audio else "none"


def _file_info(draft, check_interrupted=None):
    """Match VideoFromFile's displayed frames without materializing an RGB batch."""
    import av

    start, duration = draft.get_active_trim_window()
    crop = draft.get_active_crop_rect()
    with av.open(draft.get_stream_source(), mode="r") as container:
        if not container.streams.video:
            raise ValueError("No video stream found.")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stage("Counting video frames")
        frame, count, audio = _scan(container, stream, start, duration, check_interrupted)
        # Crops already use display coordinates, including phone rotation.
        if crop:
            size = crop[2:]
        elif ((frame.rotation or 0) // 90) % 2:
            size = (frame.height, frame.width)
        else:
            size = (frame.width, frame.height)
        return size, count, Fraction(stream.average_rate or 1), audio


def _conformed_count(count, source_rate, target_rate):
    """Match ComfyUI's frame slots if the internal video helper is unavailable."""
    if source_rate == target_rate:
        return count
    step = Fraction(target_rate) / Fraction(source_rate)
    half = Fraction(1, 2)
    # The last occupied slot can extend past the rounded duration when
    # downsampling. Work backwards to find it without allocating an index list.
    for i in reversed(range(count)):
        slot = int(i * step + half)
        if slot < (i + 1) * step:
            return max(slot + 1, int(count * step + half))
    return 0


def clip_info(draft, check_interrupted=None):
    if isinstance(draft, torch.Tensor):
        if draft.ndim != 4 or draft.shape[-1] < 3 or min(draft.shape[:3]) < 1:
            raise ValueError("Supply a nonempty RGB frame batch.")
        return (draft.shape[2], draft.shape[1]), len(draft), FPS, "none"

    from comfy_api.latest import InputImpl

    if isinstance(draft, InputImpl.VideoFromFile):
        return _file_info(draft, check_interrupted)
    if isinstance(draft, InputImpl.VideoFromList):
        try:
            from comfy_api.latest._input_impl.video_types import conformed_frame_count
        except ImportError:
            conformed_frame_count = _conformed_count

        # Create Video with a codec and Concatenate Video both store file
        # segments. ComfyUI conforms each one to the first rate before joining.
        parts = [_file_info(segment, check_interrupted) for segment in draft.videos]
        size, _, fps, audio = parts[0]
        if any(part[0] != size for part in parts):
            raise ValueError("Concatenated videos must have matching display dimensions.")
        if draft.complete_audio is not None:
            audio = "yes"
        elif any(part[3] != audio for part in parts):
            raise ValueError("Some video segments lack audio. Supply a complete soundtrack or remove audio.")
        count = sum(conformed_frame_count(n, rate, fps) for _, n, rate, _ in parts)
        return size, count, fps, audio
    audio = "unknown"
    if isinstance(draft, InputImpl.VideoFromComponents):
        audio = "yes" if draft.get_components().audio is not None else "none"
    return draft.get_dimensions(), draft.get_frame_count(), draft.get_frame_rate(), audio


def _source_memory(draft, size):
    """Report the RAM a video file needs once it's decoded. Other drafts are already in memory."""
    import comfy.model_management as mm
    from comfy_api.latest import InputImpl

    if not isinstance(draft, (InputImpl.VideoFromFile, InputImpl.VideoFromList)):
        return []
    free = mm.get_free_memory(torch.device("cpu"))
    lines = [f"Source frames   {size / 1e9:.2f} GB in system RAM   {free / 1e9:.2f} GB free"]
    if part_count(draft, size, free) > 1:
        lines.append(
            "The refiner will try to read this clip in parts to save memory. A few files can't be split."
        )
    elif size > free:
        lines.append("Not enough system RAM. Save the clip as a single MP4 file first, or shorten it.")
    return lines


def render_report(
    draft,
    sampler,
    resolution,
    encoder,
    *,
    framing="preserve",
    draft_size="auto",
    long_video="auto",
    decoder="standard",
    start_sigma=0.0,
    sharp=1.0,
    motion_guidance=0.0,
    check_interrupted=None,
):
    import folder_paths

    ic = sampler in pipeline.IC
    source, frames, fps, audio = clip_info(draft, check_interrupted)
    count = output_count(frames, fps, ic)
    size, stages, target, output = pipeline.geometry(resolution, draft_size, ic, source, framing)
    length = pipeline.choose_length(count, long_video, target, size if ic else None)
    passes = window_count(count) if count > length else 1
    strength = pipeline.schedule(sampler, start_sigma)[0]
    guide = motion_guidance and size != target
    temp = temporary_bytes(count, length, output, target, guide)
    model = "Ref2VA IC" if ic else "FL2VA"
    lines = [
        f"{model}   {sampler}   starting strength {strength:.6g}",
        f"Input   {source[0]} x {source[1]}   {frames} frames at {float(fps):.3g} fps   audio {audio}",
        f"Encoding   {size[0]} x {size[1]}   {framing}",
        f"Output   {output[0]} x {output[1]}   {count} frames at {FPS} fps   {count / FPS:.2f} s",
        f"Estimated passes   {passes} x {length} internal frames   decoder {decoder}",
        f"Temporary frame buffer   {temp / 1e9:.2f} GB on disk (excludes saved files)",
    ]
    lines[2:2] = _source_memory(draft, source_bytes(frames, source))
    if temp:
        directory = folder_paths.get_temp_directory()
        free = weights.disk_space(directory)[1]
        lines.append(f"Free   {free / 1e9:.2f} GB in {directory}")
        if free < temp:
            lines.append("Insufficient temporary space. Shorten the clip or reduce resolution.")
    if WINDOW < count <= MAX_SINGLE and long_video == "auto":
        lines.append("Auto can change the pass count with available memory.")
    if framing == "center crop" and source[0] * output[1] != source[1] * output[0]:
        lines.append("Center crop removes edges. Use preserve to keep the full frame.")
    if fps != FPS:
        lines.append("Conversion to 24 fps can skip or repeat frames.")
    if not ic:
        lines.append("FL2VA requires a scene description.")
    keys = weights.model_keys(
        "ic" if ic else "standard",
        encoder,
        decoder == "fast",
        upscale=bool(stages) and sampler != "hf8",
        sharp=sharp,
    )
    lines.append("Model check for the example filenames")
    lines.append(
        weights.setup(
            keys,
            model_roots(keys),
            filenames=weights.model_filenames,
            compact=True,
            reserve=(directory, temp) if temp else None,
        )
    )
    if decoder == "auto":
        found, _ = weights.locate(["fast_vae"], model_roots(["fast_vae"]), weights.model_filenames)
        if path := found.get("fast_vae"):
            try:
                status = weights.file_status("fast_vae", path)
                if status == "Found":
                    status = weights.FAST_DECODER_STATUS
                lines.append(f"Optional fast decoder   {status}   {path}")
            except (ValueError, OSError) as exc:
                lines.append(f"Auto will use the connected VAE. {exc}")
        else:
            lines.append("No fast decoder installed. Auto will use the connected VAE.")
    return "\n".join(lines)
