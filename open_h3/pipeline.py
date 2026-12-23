"""Native H3 conditioning, latent upscaling, Euler sampling and output geometry."""

import gc
import logging
from dataclasses import dataclass
from pathlib import Path

import torch

from . import checkpoints, weights
from .adapters import BLOCKS, LARGE_PASS_TOKENS, Refinement, check_base
from .decode import available_memory, check_decoder_memory, decode, joined_frames, prepare_decoder
from .motion import MotionGuide, encode_guide
from .progress import Progress, ready, stage
from .video import (
    FPS,
    FREE_SPACE,
    IC_FRAMES,
    MAX_SINGLE,
    WINDOW,
    Draft,
    canvas,
    encode_video,
    fit_size,
    latent_length,
    output_count,
    pass_length,
    shared_latents,
    temporary_bytes,
    window_starts,
)
from .weights import disk_space, model_filenames, required

# (computed width, computed height, displayed height)
TARGETS = {
    "768p": (1344, 768, 768),
    "1080p": (1920, 1088, 1080),
    "2K": (2560, 1440, 1440),
    "4K": (3840, 2176, 2160),
}
DRAFTS = {"768p": (1344, 768), "576p": (1024, 576), "512p": (896, 512), "384p": (672, 384)}
TASK = (
    "Enhance <Video 1> into a high-quality version of the same video. "
    "Preserve the scene, objects, camera motion, timing, and composition of every frame. "
    "Restore fine details and remove degradation. Do not continue or change the scene."
)
STANDARD = ("3 steps", "2 steps")
IC = ("up3", "up4", "hf8")
MODELS = ("model", "clip", "vae")


def schedule(sampler, start_sigma=0.0):
    if start_sigma:
        if sampler not in STANDARD or not 0.01 <= start_sigma <= 1:
            raise ValueError("Custom start_sigma requires FL2VA and a value between 0.01 and 1.")
        # Invert H3's shift-6 mapping, space the Euler steps uniformly in
        # unshifted time, then reapply the shift. Zero keeps the exact release grid.
        steps = int(sampler[0])
        raw = start_sigma / (6 - 5 * start_sigma)
        grid = [raw * (1 - i / steps) for i in range(1, steps)]
        return [start_sigma, *(6 * x / (1 + 5 * x) for x in grid), 0.0]
    if sampler == "3 steps":
        return [0.909375, 6 / 7, 2 / 3, 0.0]
    if sampler == "2 steps":
        return [0.7, 42 / 85, 0.0]
    steps = {"up3": 3, "up4": 4, "hf8": 8}[sampler]
    raw = torch.tensor([1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0])
    return (12 * raw / (1 + 11 * raw))[-steps - 1 :].tolist()


def plan(size, draft_size, ic):
    if draft_size == "auto":
        draft_size = ("384p" if ic else "576p") if size == "768p" else "768p"
    if ic and ((draft_size == "768p") == (size == "768p")):
        raise ValueError(
            "Use a 384p, 512p or 576p draft for IC at 768p, and a 768p draft for larger outputs."
        )
    width, height, keep = TARGETS[size]
    draft = DRAFTS[draft_size]
    stages = [(2560, 1440)] if height > 1440 else []
    if draft != (width, height):
        stages.append((width, height))
    return draft, stages, keep


def geometry(resolution, draft_size, ic, source, framing, *, latent_size=None):
    """Return encoder size, latent upscale stages, sampling canvas and final video size."""
    size, stages, keep = plan(resolution, draft_size, ic)
    intermediate = stages[:-1]
    w, h, _ = TARGETS[resolution]
    if framing == "preserve":
        size = latent_size or canvas(fit_size(source, size))
        display = fit_size(source, (w, keep))
        target = canvas(display)
        intermediate = [canvas(fit_size(source, stage)) for stage in intermediate]
    elif framing == "center crop":
        target = (w, h)
        display = (w, keep)
        if source[1] > source[0]:
            size, target, display = size[::-1], target[::-1], display[::-1]
            intermediate = [stage[::-1] for stage in intermediate]
        if latent_size:
            size = latent_size
            if tuple(sorted(size, reverse=True)) not in DRAFTS.values():
                raise ValueError("Choose preserve framing for a custom H3 latent size.")
    else:
        raise ValueError("Choose preserve or center crop framing.")
    # An incoming latent can already be larger than the 2K intermediate.
    stages = []
    if size != target:
        stages = [stage for stage in intermediate if max(stage) > max(size)]
        stages.append(target)
    return size, stages, target, display


def choose_length(count, long_video, target, reference, device=None):
    budget = ram = 0
    if WINDOW < count <= MAX_SINGLE and long_video == "auto":
        import comfy.model_management as mm

        budget = available_memory(device if device is not None else mm.get_torch_device())
        ram = mm.get_free_memory(torch.device("cpu"))
    return pass_length(count, long_video, target, reference, budget, ram)


def check_vae(vae):
    network = getattr(vae, "first_stage_model", None)
    if (
        getattr(vae, "latent_channels", None) != 24
        or getattr(vae, "not_video", False)
        or getattr(network, "encoder", None) is None
        or getattr(network, "decoder", None) is None
    ):
        raise ValueError(
            "Connect a MiniMax H3 video VAE with both encoder and decoder, "
            "such as minimax_h3_video_vae_fp16.safetensors."
        )


def check_clip(clip):
    """Catch another text encoder before any encoding. A wrapper without a tokenizer name is checked later."""
    name = getattr(getattr(clip, "tokenizer", None), "clip", None)
    if isinstance(name, str) and name != "qwen3vl_32b":
        raise ValueError(f"Use the MiniMax H3 Qwen3-VL 32B text encoder (CLIP type minimax), not {name}.")


def encode_prompt(clip, prompt, pixels, ic, *, sampled=False):
    kwargs = {}
    if ic:
        prompt = TASK + "\n\nScene description: " + prompt
        frames = pixels if sampled else pixels[::12].contiguous()
        kwargs["minimax_ref_items"] = [
            {"type": "video", "data": frames, "timestamps": [i / 2 for i in range(len(frames))]}
        ]
    tokens = clip.tokenize(prompt, **kwargs)
    cond = clip.encode_from_tokens_scheduled(tokens)
    if not cond or any(c[0].shape[-1] != 5120 or not c[0].shape[1] for c in cond):
        raise ValueError("Use MiniMax H3 Qwen3-VL 32B (CLIP type minimax) and a scene description.")
    if ic and not all("minimax_token_tags" in c[1] and (c[1]["minimax_token_tags"] == 0).any() for c in cond):
        raise ValueError("No video tokens from Qwen3-VL. Use the MiniMax H3 32B encoder in minimax mode.")
    return cond


def load_upscaler(path):
    import folder_paths
    from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader

    # ComfyUI expects the name relative to one of its model search paths.
    roots = folder_paths.get_folder_paths("latent_upscale_models")
    name = next(path.relative_to(root) for root in roots if path.is_relative_to(root))
    return LatentUpscaleModelLoader.execute(str(name))[0]


def upscale(latent, stages, upscaler):
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel

    for w, h in stages:
        latent = MiniMaxH3LatentUpscaleWithModel.execute(upscaler, {"samples": latent}, w, h)[0]["samples"]
    return latent


def sample(patched, refinement, positive, initial, reference, seed, known=None):
    """Refine one window. known holds finished latents from the previous one to start with and continue from."""
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    from comfy.ldm.minimax.model import patchify_video, unpatchify_video
    from comfy.nested_tensor import NestedTensor

    sigmas = refinement.sigmas
    # A 2K IC pass packs ~177k tokens. Dynamic VRAM can otherwise leave the
    # encoder, upscaler and their allocator cache resident during attention.
    tokens = initial.shape[-3:].numel() // 4
    if reference is not None:
        tokens += reference.shape[-3:].numel() // 4
    if tokens > LARGE_PASS_TOKENS:
        mm.free_memory(tokens * 80_000, patched.load_device)
        mm.soft_empty_cache()

    rng = torch.Generator(device=patched.load_device).manual_seed(seed)

    def noise_like(z):
        t, h, w = z.shape[-3:]
        rows = torch.randn(
            (t * (h // 2) * (w // 2), 96), device=patched.load_device, dtype=torch.float32, generator=rng
        )
        return unpatchify_video(rows, t, h // 2, w // 2).to(z.device)

    if reference is not None:
        t, h, w = reference.shape[-3:]
        # Both draws use a single generator in patch order. Bypass the native
        # per-reference RNG, keeping the reference time at 0.999.
        anchor = 0.999 * reference.float() + 0.001 * noise_like(reference)
        block = {
            "kind": "video",
            "latent_t": t,
            "latent_h": h,
            "latent_w": w,
            "ref_audio_t": 0,
            "latent": anchor,
        }
        positive = [
            [emb, {**meta, "minimax_refs": [block], "minimax_visual_cond_noise_aug": 0.999}]
            for emb, meta in positive
        ]

        anchor_rows = patchify_video(anchor)

        def reference_rows(payload, device):
            latent_ref = payload["cond_video_latents"][0]
            rows = anchor_rows if latent_ref is anchor else patchify_video(latent_ref)
            return rows.to(device)

        patched.add_object_patch("diffusion_model._cond_video_rows", reference_rows)
    zeros = torch.zeros_like(refinement.silence, device=initial.device)
    noise = NestedTensor((noise_like(initial), zeros))
    mask = None
    if known is not None:
        shared = known.shape[2]
        initial = torch.cat([known.to(initial), initial[:, :, shared:]], dim=2)
        # H3 gives masked latent frames the time of finished video, as it does for a first frame.
        mask = torch.ones_like(initial[:, :1])
        mask[:, :, :shared] = 0
        mask = NestedTensor((mask, torch.ones_like(zeros[:, :1])))
    latent = NestedTensor((initial.float(), zeros))

    output = comfy.sample.sample_custom(
        patched,
        noise,
        1.0,
        comfy.samplers.sampler_object("euler"),
        torch.tensor(sigmas),
        positive,
        [],
        latent,
        noise_mask=mask,
        seed=seed,
    )
    video = output.unbind()[0]
    if not torch.isfinite(video).all():
        raise RuntimeError("The H3 sampler produced nonfinite values. Check model and precision settings.")
    return video


def _draft_latent(draft):
    z = draft["samples"]
    if getattr(z, "is_nested", False):
        z = z.tensors[0]
    # This input is one original H3 draft, before any overlapping refinement.
    length, _, count, _ = checkpoints.layout({**draft, "samples": z})
    if z.shape[0] != 1:
        raise ValueError("Connect a single H3 draft latent, not a batch of refined windows.")
    latent_size = (z.shape[-1] * 16, z.shape[-2] * 16)
    source = tuple(draft.get("open_h3_crop", latent_size)) if draft.get("open_h3_resize") else latent_size
    return z, length, count, latent_size, source


def check_settings(draft, prompt, sampler, start_sigma, motion_guidance):
    """Check what needs neither a model nor decoded frames. Return the noise schedule."""
    if not 0 <= motion_guidance <= 1:
        raise ValueError("Motion guidance must be between 0 and 1.")
    if sampler in STANDARD and not prompt.strip():
        raise ValueError("Describe the scene or paste the original H3 prompt.")
    if sampler in IC and isinstance(draft, dict):
        raise ValueError("IC needs the original video or RGB frames for Qwen vision conditioning.")
    return schedule(sampler, start_sigma)


def find_files(ic, upscale, sharp, decoder, download_missing):
    """Return installed and missing auxiliary files. Raise if a missing one can't be downloaded."""
    import folder_paths

    keys = required(ic, upscale, sharp)
    if decoder == "fast":
        keys.append("fast_vae")
    categories = {weights.ASSETS[key].category for key in keys}
    roots = {key: [Path(p) for p in folder_paths.get_folder_paths(key)] for key in categories}
    return weights.plan_install(keys, roots, download_missing, filenames=model_filenames)


def _check_length(draft):
    """Reject a clearly short clip for IC. Metadata can be a few frames off, so refine() counts exactly."""
    if isinstance(draft, torch.Tensor):
        count = len(draft)
    else:
        try:
            count = round(float(draft.get_duration()) * FPS)
        except (ValueError, OSError):
            return  # No usable duration. The clip may still decode.
        if count + 5 >= IC_FRAMES:
            return
    output_count(count, FPS, True)


def check_before_loading(
    draft,
    prompt,
    resolution,
    draft_size,
    sampler,
    download_missing,
    sharp=1.0,
    start_sigma=0.0,
    framing="preserve",
    motion_guidance=0.0,
    decoder="standard",
    **inputs,
):
    """Return the connected models ComfyUI hasn't loaded yet, after checking everything that doesn't need them.

    The base, text encoder and VAE take about 42 GB, so a bad setting should stop a render first.
    """
    waiting = [name for name in MODELS if name in inputs and inputs[name] is None]
    if not waiting:
        return waiting
    ic = sampler in IC
    check_settings(draft, prompt, sampler, start_sigma, motion_guidance)
    if isinstance(draft, dict):
        *_, latent_size, source = _draft_latent(draft)
        _, stages, _, _ = geometry(resolution, draft_size, ic, source, framing, latent_size=latent_size)
    else:
        if "vae" not in inputs:
            check_vae(None)
        _, stages, _ = plan(resolution, draft_size, ic)
        if ic:
            _check_length(draft)
    find_files(ic, bool(stages) and sampler != "hf8", sharp, decoder, download_missing)
    return waiting


@dataclass
class _RenderDecoder:
    """The decoder shared by the sampling and decode stages of a combined node."""

    mode: str
    fast: object = None

    def check_capacity(self, length, height, width):
        if self.fast is None:
            return
        shape = (1, 24, latent_length(length), height // 16, width // 16)
        self.fast = check_decoder_memory(self.fast, self.mode, shape, before_sampling=True)
        if self.fast is None:
            # ComfyUI's VAE and patcher can reference one another. Release
            # the rejected model's host tensors before allocating sampler state.
            gc.collect()


def refine(
    draft,
    model,
    clip,
    vae,
    prompt,
    resolution,
    draft_size,
    sampler,
    seed,
    download_missing,
    sharp=1.0,
    start_sigma=0.0,
    long_video="auto",
    audio=None,
    progress=None,
    framing="preserve",
    motion_guidance=0.0,
    *,
    render_decoder=None,
    before_sampling=None,
):
    import comfy.model_management as mm
    import folder_paths

    ic = sampler in IC
    sigmas = check_settings(draft, prompt, sampler, start_sigma, motion_guidance)
    check_base(model, ic)
    check_clip(clip)
    direct = isinstance(draft, dict)
    latent_size = None
    if direct:
        z, length, count, latent_size, actual_size = _draft_latent(draft)
        if audio is None:
            audio = draft.get("open_h3_audio")
    else:
        check_vae(vae)
        stage("Reading draft and checking render settings")
        source = Draft.read(draft, ic)
        count = source.count
        actual_size = (source.frames.shape[2], source.frames.shape[1])
        if audio is None:
            audio = source.audio
    size, stages, (w, h), (out_w, out_h) = geometry(
        resolution, draft_size, ic, actual_size, framing, latent_size=latent_size
    )
    logging.info(
        "Open H3 %s: source %s, draft %s, canvas %dx%d, output %dx%d",
        framing,
        actual_size,
        size,
        w,
        h,
        out_w,
        out_h,
    )
    if not direct:
        length = choose_length(count, long_video, (w, h), size if ic else None, model.load_device)

    use_upscaler = bool(stages) and sampler != "hf8"
    download_bar = Progress(100)

    def report(done, total):
        mm.throw_exception_if_processing_interrupted()
        download_bar.update(100 * done // total)

    def check_storage(length):
        need = temporary_bytes(
            count, length, (out_w, out_h), (w, h), not direct and motion_guidance and size != (w, h)
        )
        if need:
            temp = folder_paths.get_temp_directory()
            if disk_space(temp)[1] < need:
                raise OSError(
                    f"Open H3 needs {need / 1e9:.1f} GB free in {temp}. Try a shorter clip or lower resolution. "
                    + FREE_SPACE
                )
            return temp, need
        return None

    reserve = check_storage(length)
    stage("Checking adapters and upscaler")
    decoder = render_decoder.mode if render_decoder else "standard"
    paths, missing = find_files(ic, use_upscaler, sharp, decoder, download_missing)
    if render_decoder:
        # Budget all pending transfers together, but load the decoder first so a
        # bad file never triggers adapter downloads or wastes a sampling pass.
        if missing:
            weights.check_space(missing, reserve)
        path = paths.pop("fast_vae", None) or missing.pop("fast_vae", None)
        render_decoder.fast = prepare_decoder(render_decoder.mode, download_missing, path=path)
        if not direct and long_video == "auto" and length > WINDOW:
            # A non-dynamic VAE can now occupy several GB of host memory.
            length = choose_length(count, long_video, (w, h), size if ic else None, model.load_device)
        render_decoder.check_capacity(length, h, w)
        reserve = check_storage(length)
    if missing:
        weights.install(missing, report, notify=stage, reserve=reserve)
        paths.update(missing)
        check_storage(length)
    upscaler = load_upscaler(paths["upscaler"]) if use_upscaler else None
    units = len(sigmas) * BLOCKS

    def passes(length, *, retry=False):
        starts = [0] if count <= length else window_starts(count)
        stage(
            f"{'Ref2VA IC' if ic else 'FL2VA'}   {out_w} x {out_h}   {count} frames at {FPS} fps   "
            f"{framing}   {sampler}   {len(starts)} pass(es)   audio {'yes' if audio is not None else 'no'}"
        )
        bar = progress or Progress()
        # The combined nodes decode after writing the recovery checkpoint.
        bar.start((units + (BLOCKS if progress else 0)) * len(starts))

        def on_block(step, index):
            mm.throw_exception_if_processing_interrupted()
            bar.update(sample_base + step * BLOCKS + index)

        n_passes = len(starts)
        prep_total = n_passes * BLOCKS
        step_units = (len(sigmas) - 1) * BLOCKS
        t = latent_length(length)
        references = []
        guides = []
        prompt_frames = []
        # Run each model stage across all windows together so the VAE, Qwen3-VL,
        # upscaler and DiT stay warm in VRAM instead of evicting one another per pass.
        for index, start in enumerate(starts):
            prefix = f"Pass {index + 1}/{n_passes}   "
            mm.throw_exception_if_processing_interrupted()
            logging.info(
                "Open H3 pass %d/%d at frame %d of %d (%d padded frames)",
                index + 1,
                n_passes,
                start,
                count,
                length,
            )
            stage(prefix + ("Reading latent" if direct else "Encoding draft"))
            pixels = None if direct else source.window(start, size, length, preserve=framing == "preserve")
            real_frames = min(length, count - start)
            reference = z if direct else encode_video(vae, pixels, real_frames)
            if tuple(reference.shape) != (1, 24, t, size[1] // 16, size[0] // 16):
                raise ValueError(f"Unexpected H3 video VAE latent shape {tuple(reference.shape)}.")
            guide = None
            if motion_guidance and not direct:
                guide = reference
                if size != (w, h):
                    mm.throw_exception_if_processing_interrupted()
                    stage(prefix + f"Encoding motion reference at {w} x {h}")
                    guide = encode_guide(source, pixels, start, (w, h), framing, vae)
            references.append(reference)
            guides.append(guide)
            if ic:
                prompt_frames.append(pixels if n_passes == 1 else pixels[::12].contiguous())
            del pixels
            bar.update((index + 1) * BLOCKS // 3)
        if not direct:
            source.release(retry=retry)  # A long clip can hold tens of GB that sampling needs.

        positives = []
        if ic:
            for index in range(n_passes):
                prefix = f"Pass {index + 1}/{n_passes}   "
                mm.throw_exception_if_processing_interrupted()
                stage(prefix + "Encoding prompt")
                if n_passes == 1:
                    positives.append(encode_prompt(clip, prompt, prompt_frames[index], True))
                else:
                    positives.append(encode_prompt(clip, prompt, prompt_frames[index], True, sampled=True))
                prompt_frames[index] = None
                bar.update(n_passes * BLOCKS // 3 + (index + 1) * BLOCKS // 3)
        else:
            mm.throw_exception_if_processing_interrupted()
            stage("Pass 1/" + f"{n_passes}   Encoding prompt")
            positive = encode_prompt(clip, prompt, None, False)
            positives = [positive] * n_passes
            bar.update(2 * n_passes * BLOCKS // 3)
        del prompt_frames

        initials = []
        for index in range(n_passes):
            prefix = f"Pass {index + 1}/{n_passes}   "
            mm.throw_exception_if_processing_interrupted()
            reference = references[index]
            if sampler == "hf8":
                initial = reference.new_zeros(1, 24, t, h // 16, w // 16)
            elif use_upscaler:
                stage(prefix + "Upscaling latent")
                initial = upscale(reference, stages, upscaler)
            else:
                initial = reference
            initials.append(initial)
            if not ic:
                references[index] = None
            bar.update(round(prep_total * (2 + (index + 1) / n_passes) / 3))

        if before_sampling:
            before_sampling(count, length, (out_w, out_h))
        patched = model.clone()
        refinement = Refinement(patched, paths, sigmas, sharp, on_block, frames=length)
        latents = []
        for index in range(n_passes):
            sample_base = prep_total + index * step_units
            prefix = f"Pass {index + 1}/{n_passes}   "
            mm.throw_exception_if_processing_interrupted()
            reference = references[index]
            initial = initials[index]
            guide = guides[index]
            positive = positives[index]
            references[index] = initials[index] = guides[index] = positives[index] = None
            window_model = patched
            if motion_guidance:
                # A native draft latent has no RGB reference. Use its enlarged latent directly.
                if guide is None:
                    guide = initial
                if guide.shape != initial.shape:
                    raise ValueError("The motion reference and H3 sampling canvas must match.")
                if sampler != "hf8" and guide is not initial:
                    initial = torch.lerp(initial.float(), guide.to(initial.device).float(), motion_guidance)
                # Each window gets one hook with its own reference. Never stack them on the base model.
                window_model = patched.clone()
                window_model.set_model_sampler_post_cfg_function(MotionGuide(guide, motion_guidance))
            stage(prefix + f"Sampling with {sampler}")
            # Windows sampled on their own invent different details, which shows when they're blended.
            known = latents[-1][:, :, -shared_latents(*starts[index - 1 : index + 1]) :] if index else None
            samples = sample(
                window_model, refinement, positive, initial, reference if ic else None, seed, known
            )
            latents.append(samples.cpu())
            del reference, initial, samples, window_model, guide, positive
            bar.update(sample_base + step_units)

        latent = {
            "samples": latents[0] if len(starts) == 1 else torch.cat(latents, dim=0),
            "open_h3_window_starts": starts,
            "open_h3_frame_count": count,
            "open_h3_crop": [out_w, out_h],
        }
        if framing == "preserve" and (w, h) != (out_w, out_h):
            latent["open_h3_resize"] = True
        if audio is not None:
            end = round(count * audio["sample_rate"] / FPS)
            latent["open_h3_audio"] = {**audio, "waveform": audio["waveform"][..., :end].cpu()}
        return latent

    try:
        if not direct and long_video == "auto" and length > WINDOW:
            try:
                return passes(length, retry=True)
            except Exception as exc:
                mm.raise_non_oom(exc)
                stage("Single pass ran out of memory. Using overlapping windows.", level=logging.WARNING)
            # Release the exception traceback (and tensors) before retrying.
            mm.soft_empty_cache()
            length = WINDOW
            check_storage(length)
        return passes(length)
    finally:
        # An error keeps passes() and everything it shares with this function. See ready().
        source = None


@ready("Video ready")
def run(
    draft,
    model,
    clip,
    vae,
    prompt,
    resolution,
    draft_size,
    sampler,
    seed,
    download_missing,
    sharp=1.0,
    start_sigma=0.0,
    long_video="auto",
    checkpoint="on failure",
    decoder="standard",
    framing="preserve",
    motion_guidance=0.0,
):
    render_decoder = _RenderDecoder(decoder) if decoder != "standard" else None
    progress = Progress()
    joined = None

    def reserve(count, length, size):
        # Something else can fill the disk during sampling. Claim the space for a large result first, once
        # motion guidance no longer needs its own.
        nonlocal joined
        if temporary_bytes(count, length, size, size):
            joined = joined_frames(count, *size)

    try:
        latent = refine(
            draft,
            model,
            clip,
            vae,
            prompt,
            resolution,
            draft_size,
            sampler,
            seed,
            download_missing,
            sharp,
            start_sigma,
            long_video,
            progress=progress,
            framing=framing,
            motion_guidance=motion_guidance,
            render_decoder=render_decoder,
            before_sampling=reserve,
        )
    except BaseException:
        joined = None  # Shared with refine(), like its source. See the end of refine().
        raise
    path = None
    if checkpoint != "off":
        stage("Saving recovery checkpoint")
        try:
            path = checkpoints.save(latent)
        except OSError as exc:
            if checkpoint == "keep":
                raise
            stage(f"No recovery checkpoint was saved ({exc}).", level=logging.WARNING)

    def report(done):
        progress.update(progress.total - round((len(latent["samples"]) - done) * BLOCKS))

    fast = render_decoder.fast if render_decoder else None
    try:
        video, frames = decode(
            latent,
            vae,
            decoder if fast is not None else "standard",
            report=report,
            fast=fast,
            frames=joined,
        )
    except BaseException as exc:  # ComfyUI's cancel isn't an Exception.
        if path is None:
            raise
        hint = (
            f"The sampled video is saved as {path.name}. Use the Open H3 Recover Video workflow to decode it."
        )
        stage(hint, level=logging.WARNING)
        if not isinstance(exc, Exception):
            raise
        # ComfyUI's error dialog only shows this text. It needs the original type to recognize an OOM.
        message, args = f"{exc}\n\n{hint}", exc.args
        exc.args = (message,)
        if str(exc) == message:
            raise
        exc.args = args
        raise RuntimeError(message) from exc
    if path and checkpoint == "on failure":
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logging.warning("Could not remove Open H3 checkpoint %s", path)
    return video, frames, latent
