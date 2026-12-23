"""ComfyUI V3 nodes. All model management stays with native ComfyUI loaders."""

from pathlib import Path

import folder_paths
from comfy_api.latest import InputImpl, io, ui

from . import caption, checkpoints, pipeline, preflight, weights
from .decode import DECODERS, decode
from .progress import Progress, ready, stage

CATEGORY = "video/Open H3"
LATEST_CHECKPOINT = "Latest checkpoint"


def _is_base(name):
    return (
        "h3" in name and "pruned" in name and ("fl2va" in name or "ref2va" in name) and "viggle" not in name
    )


def _is_encoder(name):
    return "h3" in name and "32b" in name


def _is_video_vae(name):
    return "h3" in name and "video_vae" in name


def _is_caption_model(name):
    return (
        "qwen3vl" in name.replace("-", "").replace("_", "")
        and any(size in name for size in ("2b", "4b", "8b"))
        and "32b" not in name
        and "h3" not in name
    )


MODEL_INPUTS = {
    "base": ("diffusion_models", _is_base, ("fl2va", "ref2va")),
    "text_encoder": ("text_encoders", _is_encoder, weights.ENCODERS),
    "video_vae": ("vae", _is_video_vae, ("video_vae",)),
    "caption_model": ("text_encoders", _is_caption_model, ("caption",)),
}


def _installed(category, include):
    names = [n for n in weights.model_filenames(category) if include(Path(n).name.lower())]
    return sorted(names, key=lambda n: (len(Path(n).parts), n))


def _preferred(keys, by_name):
    return next((key for key in keys if weights.ASSETS[key].name in by_name), keys[0])


def _encoder_input():
    names = {Path(name).name.lower() for name in weights.model_filenames("text_encoders")}
    return io.Combo.Input(
        "encoder",
        options=list(weights.ENCODERS),
        default=_preferred(weights.ENCODERS, names),
        tooltip="NVFP4 is 15.7 GB and doesn't need a Blackwell GPU. INT8 is 27.1 GB. You only need one.",
    )


def _model_input(widget, tooltip=None):
    # ComfyUI uses the option list as its inventory when checking for missing models.
    category, include, keys = MODEL_INPUTS[widget]
    defaults = [weights.ASSETS[key].name for key in keys]
    installed = _installed(category, include)
    by_name = {Path(name).name.lower() for name in installed}
    # Saved examples can address an installed file by basename even when it's in a subfolder.
    aliases = [name for name in defaults if name in by_name and name not in installed]
    preferred = weights.ASSETS[_preferred(keys, by_name)].name
    installed.sort(key=lambda n: Path(n).name.lower() != preferred)
    return io.Combo.Input(
        widget,
        options=installed + aliases,
        default=installed[0] if installed else preferred,
        tooltip=tooltip,
    )


def _validate_models(**values):
    # Let execute() explain how to install the example weights. Keep the normal
    # combo restriction for every other filename, including explicit subpaths.
    for widget, value in values.items():
        category, include, keys = MODEL_INPUTS[widget]
        if value is None or any(value == weights.ASSETS[key].name for key in keys):
            continue
        if value not in _installed(category, include):
            return (
                f"Unknown {widget} file. Choose a file from models/{category}/ and refresh node definitions."
            )
    return True


def _alternative(category, include):
    return next((n for n in _installed(category, include) if folder_paths.get_full_path(category, n)), None)


def _loader_name(category, name):
    if Path(name).name != name or folder_paths.get_full_path(category, name):
        return name
    # An example's bare filename may already be installed in a subfolder.
    return _alternative(category, lambda n: n == name.lower()) or name


class OpenH3Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3Loader",
            display_name="Load Open H3 Models",
            category=CATEGORY,
            description="Load a pruned MiniMax H3 base, Qwen3-VL and the video VAE. Use Ref2VA for IC or FL2VA for standard.",
            inputs=[
                _model_input(
                    "base",
                    "Choose FL2VA for Open H3 Regenerate 2K, or Ref2VA for Open H3 Regenerate 2K IC.",
                ),
                _model_input("text_encoder", "Qwen3-VL 32B for MiniMax H3, in NVFP4 or INT8."),
                _model_input("video_vae", "Full H3 video VAE. The optional fast decoder can't replace it."),
            ],
            outputs=[io.Model.Output(), io.Clip.Output(), io.Vae.Output()],
        )

    @classmethod
    def validate_inputs(cls, base=None, text_encoder=None, video_vae=None):
        return _validate_models(base=base, text_encoder=text_encoder, video_vae=video_vae)

    @classmethod
    def execute(cls, base, text_encoder, video_vae):
        import nodes

        base = _loader_name("diffusion_models", base)
        text_encoder = _loader_name("text_encoders", text_encoder)
        video_vae = _loader_name("vae", video_vae)
        missing = {
            category: name
            for category, name in (
                ("diffusion_models", base),
                ("text_encoders", text_encoder),
                ("vae", video_vae),
            )
            if not folder_paths.get_full_path(category, name)
        }
        if missing:
            lines = [f"Missing models/{category}/{name}" for category, name in missing.items()]
            if "text_encoders" in missing and (other := _alternative("text_encoders", _is_encoder)):
                lines.append(f"Select the installed encoder {other} in text_encoder to reuse it.")
            if "diffusion_models" in missing:
                variant = "ref2va" if "ref2va" in Path(base).name.lower() else "fl2va"
                if other := _alternative("diffusion_models", lambda n: _is_base(n) and variant in n):
                    lines.append(f"Select the installed model {other} in base to reuse it.")
                elif other := _alternative("diffusion_models", _is_base):
                    workflow = "FL2VA" if variant == "ref2va" else "Ref2VA IC"
                    lines.append(f"To use the installed {other}, open a {workflow} workflow.")
            if "vae" in missing and (other := _alternative("vae", _is_video_vae)):
                lines.append(f"Select the installed VAE {other} in video_vae to reuse it.")
            lines.append(
                "Run Download Open H3 Models if you need the missing files, then refresh node definitions. "
                "Manual downloads are available at https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main"
            )
            raise FileNotFoundError("\n".join(lines))
        stage("Loading the H3 base model")
        (model,) = nodes.UNETLoader().load_unet(base, "default")
        stage("Loading the text encoder")
        (clip,) = nodes.CLIPLoader().load_clip(text_encoder, "minimax")
        stage("Loading the video VAE")
        (vae,) = nodes.VAELoader().load_vae(video_vae)
        return io.NodeOutput(model, clip, vae)


class OpenH3DownloadModels(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3DownloadModels",
            display_name="Download Open H3 Models",
            category=CATEGORY,
            description="Check installed files or download missing weights from Hugging Face. Connect report to Preview as Text.",
            is_output_node=True,
            inputs=[
                io.Combo.Input(
                    "variant",
                    options=["FL2VA", "Ref2VA IC", "both"],
                    tooltip="FL2VA adds texture and handles short clips. Ref2VA IC stays closer to the draft. "
                    "Plan for about 50 GB, 51 GB or 78 GB with the NVFP4 encoder.",
                ),
                _encoder_input(),
                io.Boolean.Input(
                    "fast_decoder", default=False, tooltip="Include the optional 6.47 GB decoder."
                ),
                io.Combo.Input(
                    "action",
                    options=["check", "download missing", "verify"],
                    default="check",
                    tooltip="Check names, sizes and disk space. Verify reads installed files to check SHA-256.",
                ),
            ],
            outputs=[io.String.Output(display_name="report")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")  # Files and free space can change between identical runs.

    @classmethod
    def execute(cls, variant, encoder, fast_decoder, action):
        import comfy.model_management as mm
        from comfy.utils import ProgressBar

        keys = weights.model_keys(
            {"FL2VA": "standard", "Ref2VA IC": "ic", "both": "both"}[variant], encoder, fast_decoder
        )
        bar = ProgressBar(100)

        def progress(done, total):
            mm.throw_exception_if_processing_interrupted()
            bar.update_absolute(done * 100 // total)

        stage("Checking installed models and free space")
        report = weights.setup(
            keys,
            preflight.model_roots(keys),
            action,
            filenames=weights.model_filenames,
            notify=stage,
            progress=progress,
        )
        stage(report.splitlines()[0])
        return io.NodeOutput(report, ui=ui.PreviewText(report))


class OpenH3ExampleVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3ExampleVideo",
            display_name="Open H3 Hummingbird Example",
            category=CATEGORY,
            description="Load the bundled five-second 576p draft. Replace with Load Video for your own clip.",
            inputs=[],
            outputs=[io.Video.Output(display_name="draft")],
        )

    @classmethod
    def execute(cls):
        path = Path(__file__).resolve().parents[1] / "docs" / "examples" / "hummingbird.mp4"
        if not path.is_file():
            raise FileNotFoundError("Missing bundled hummingbird.mp4. Replace this node with Load Video.")
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)))


def strength_input(shared=True):
    """FL2VA's main creative control. Nodes that also run IC keep it under Advanced."""
    return io.Float.Input(
        "start_sigma",
        default=0.0,
        min=0.0,
        max=1.0,
        step=0.01,
        optional=True,
        advanced=shared,
        display_name="regeneration strength" + (" (FL2VA)" if shared else ""),
        tooltip="0 uses the exact sampler preset. Try 0.8 for less redraw than the 3-step preset. "
        "Higher values allow more change." + (" Leave at 0 for IC." if shared else ""),
    )


def seed_input():
    return io.Int.Input(
        "seed", default=42, min=0, max=2**62 - 1, control_after_generate=io.ControlAfterGenerate.fixed
    )


def motion_input():
    return io.Float.Input(
        "motion_guidance",
        default=0.0,
        min=0.0,
        max=1.0,
        step=0.05,
        optional=True,
        advanced=True,
        display_name="motion guidance (experimental)",
        tooltip="0 keeps the normal sampler. Use the draft's motion to guide denoising across the entire frame. "
        "Adds a target-size VAE encode for upscaled video. High values can soften detail or leave trails.",
    )


def duration_input():
    return io.Combo.Input(
        "long_video",
        options=["auto", "windows", "single pass"],
        default="auto",
        optional=True,
        advanced=True,
        tooltip="Auto tries one pass up to 15 seconds when memory allows. "
        "Windows always uses overlapping 124-frame passes. Single pass forces one attempt up to 15 seconds.",
    )


def framing_input():
    return io.Combo.Input(
        "framing",
        options=["center crop", "preserve"],
        default="preserve",
        optional=True,
        tooltip="Preserve keeps the full frame and fits the original aspect ratio inside the selected resolution. "
        "Center crop fills the original landscape or portrait preset.",
    )


def decoder_input():
    return io.Combo.Input(
        "decoder",
        options=list(DECODERS),
        default="standard",
        optional=True,
        advanced=True,
        tooltip="Standard uses the connected VAE. Auto tries an installed fast decoder. "
        "Fast requires StreamRender / Sol-H3-VAE (6.5 GB). Both fall back to the connected VAE on low memory.",
    )


class OpenH3Preflight(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3Preflight",
            display_name="Open H3 Preflight",
            category=CATEGORY,
            description="Estimate output, passes and temporary space without loading models. Connect report to Preview as Text.",
            is_output_node=True,
            inputs=[
                io.MultiType.Input("draft", [io.Video, io.Image]),
                io.Combo.Input(
                    "sampler",
                    options=[*pipeline.STANDARD, *pipeline.IC],
                    tooltip="2 or 3 steps selects FL2VA. up3, up4 and hf8 select Ref2VA IC.",
                ),
                io.Combo.Input("resolution", options=list(pipeline.TARGETS), default="768p"),
                _encoder_input(),
                framing_input(),
                io.Combo.Input(
                    "draft_size", options=["auto", *pipeline.DRAFTS], advanced=True, optional=True
                ),
                duration_input(),
                decoder_input(),
                strength_input(),
                io.Float.Input(
                    "sharp", default=1.0, min=0.0, max=2.0, step=0.05, optional=True, advanced=True
                ),
                motion_input(),
            ],
            outputs=[io.String.Output(display_name="report")],
        )

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, **kwargs):
        import comfy.model_management as mm

        try:
            report = preflight.render_report(
                **kwargs, check_interrupted=mm.throw_exception_if_processing_interrupted
            )
        except (ValueError, OSError) as exc:
            report = f"Preflight failed. {exc}"
        stage(report.splitlines()[0])
        return io.NodeOutput(report, ui=ui.PreviewText(report))


def schema(ic):
    variants = pipeline.IC if ic else pipeline.STANDARD
    base = "Ref2VA" if ic else "FL2VA"
    return io.Schema(
        node_id="OpenH3RegenerateIC" if ic else "OpenH3Regenerate",
        display_name="Open H3 Regenerate 2K" + (" IC" if ic else ""),
        category=CATEGORY,
        search_aliases=["MiniMax", "upscale video", "NVIDIA"],
        description=(
            "Keep the draft in context to preserve faces, motion and lettering."
            if ic
            else "Refine a video with the merged FL2VA, Turbo and Sharp adapter."
        )
        + " Returns one 24 fps video with the source soundtrack.",
        inputs=[
            io.MultiType.Input(
                "draft",
                [io.Video, io.Image],
                tooltip=(
                    "Video or 24 fps RGB batch. "
                    + ("IC needs at least 113 frames at 24 fps. " if ic else "")
                    + "Portrait inputs use a portrait canvas. Auto selects a pass length based on memory."
                ),
            ),
            # Lazy inputs let check_lazy_status run before ComfyUI loads the models.
            io.Model.Input(
                "model",
                lazy=True,
                tooltip=f"Pruned H3 {base} without additional Turbo or HyperFlow LoRAs.",
            ),
            io.Clip.Input("clip", lazy=True, tooltip="MiniMax H3 Qwen3-VL 32B."),
            io.Vae.Input("vae", lazy=True, tooltip="MiniMax H3 video VAE."),
            io.String.Input(
                "prompt",
                multiline=True,
                default="",
                dynamic_prompts=False,
                tooltip="Paste the original draft prompt." + (" May be empty." if ic else ""),
            ),
            io.Combo.Input(
                "resolution",
                options=list(pipeline.TARGETS),
                default="768p",
                tooltip="Start at 768p to check memory use. Preserve framing uses this as the bounding box.",
            ),
            io.Combo.Input(
                "sampler",
                options=list(variants),
                default=variants[0],
                tooltip=(
                    "up3 and up4 start from the enlarged draft. hf8 starts from noise."
                    if ic
                    else "Three Euler steps for detail or two for a gentler pass."
                ),
            ),
            seed_input(),
            io.Combo.Input(
                "draft_size",
                options=["auto", *pipeline.DRAFTS] if ic else ["auto", "768p", "576p"],
                default="auto",
                advanced=True,
                tooltip="Canvas used for encoding. Auto follows the release presets.",
            ),
            *(
                [
                    io.Float.Input(
                        "sharp",
                        default=1.0,
                        min=0.0,
                        max=2.0,
                        step=0.05,
                        advanced=True,
                        tooltip="Strength of LMS Sharp. Set to zero to disable.",
                    )
                ]
                if ic
                else []
            ),
            io.Boolean.Input(
                "download_missing",
                default=False,
                tooltip="Fetch missing adapters and upscaler (up to 9.1 GB). Selecting fast also allows a 6.5 GB decoder download.",
            ),
            *([] if ic else [strength_input(shared=False)]),
            duration_input(),
            io.Combo.Input(
                "checkpoint",
                options=["on failure", "keep", "off"],
                default="on failure",
                optional=True,
                advanced=True,
                tooltip="Save sampled latents and source audio to output/open_h3_latents before decode. "
                "On failure removes the file after a successful decode. Keep retains it for later use.",
            ),
            decoder_input(),
            framing_input(),
            motion_input(),
        ],
        outputs=[
            io.Video.Output(display_name="video"),
            io.Image.Output(display_name="frames"),
            io.Latent.Output(
                display_name="latent",
                tooltip="One padded latent per pass, stacked on the batch axis. Use video or frames for the joined result.",
            ),
        ],
    )


class OpenH3Regenerate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(False)

    @classmethod
    def check_lazy_status(cls, **kwargs):
        return pipeline.check_before_loading(**kwargs)

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(*pipeline.run(**kwargs))


class OpenH3RegenerateIC(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema(True)

    @classmethod
    def check_lazy_status(cls, **kwargs):
        return pipeline.check_before_loading(**kwargs)

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(*pipeline.run(**kwargs))


class OpenH3RefineLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3RefineLatent",
            display_name="Open H3 Refine Latent",
            category=CATEGORY + "/advanced",
            description="Sample without decoding. Choose 2 or 3 steps for FL2VA, up3/up4/hf8 for Ref2VA IC.",
            inputs=[
                io.MultiType.Input(
                    "draft",
                    [io.Video, io.Image, io.Latent],
                    tooltip="IC requires a video or RGB frames. FL2VA also accepts one native H3 draft latent.",
                ),
                io.Model.Input(
                    "model",
                    lazy=True,
                    tooltip="Pruned H3 base. FL2VA for 2 or 3 steps, Ref2VA for up3, up4 and hf8.",
                ),
                io.Clip.Input("clip", lazy=True, tooltip="MiniMax H3 Qwen3-VL 32B."),
                io.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    dynamic_prompts=False,
                    tooltip="Paste the original draft prompt. May be empty for IC.",
                ),
                io.Combo.Input(
                    "resolution",
                    options=list(pipeline.TARGETS),
                    default="768p",
                    tooltip="Start at 768p to check memory use. Preserve framing uses this as the bounding box.",
                ),
                io.Combo.Input(
                    "sampler",
                    options=[*pipeline.STANDARD, *pipeline.IC],
                    tooltip="2 or 3 steps need the FL2VA base. up3, up4 and hf8 need Ref2VA.",
                ),
                seed_input(),
                io.Combo.Input(
                    "draft_size",
                    options=["auto", *pipeline.DRAFTS],
                    default="auto",
                    advanced=True,
                    tooltip="Used for video and RGB inputs. A draft latent provides its own size.",
                ),
                io.Float.Input(
                    "sharp",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    advanced=True,
                    tooltip="LMS Sharp strength for IC only.",
                ),
                io.Boolean.Input(
                    "download_missing",
                    default=False,
                    tooltip="Fetch missing adapters and upscaler (up to 9.1 GB).",
                ),
                io.Boolean.Input(
                    "save_checkpoint",
                    default=True,
                    tooltip="Keep a recoverable copy with audio in output/open_h3_latents.",
                ),
                io.Vae.Input("vae", optional=True, lazy=True, tooltip="Required for VIDEO or IMAGE drafts."),
                io.Audio.Input(
                    "audio", optional=True, tooltip="Override the soundtrack or supply decoded H3 audio."
                ),
                strength_input(),
                duration_input(),
                framing_input(),
                motion_input(),
            ],
            outputs=[io.Latent.Output(display_name="latent"), io.String.Output(display_name="checkpoint")],
        )

    @classmethod
    def check_lazy_status(cls, **kwargs):
        return pipeline.check_before_loading(**kwargs)

    @classmethod
    def execute(cls, save_checkpoint, vae=None, **kwargs):
        with ready("Latent ready"):
            latent = pipeline.refine(vae=vae, **kwargs)
            if save_checkpoint:
                stage("Saving recovery checkpoint")
            name = checkpoints.save(latent).name if save_checkpoint else ""
            return io.NodeOutput(latent, name)


class OpenH3Decode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3Decode",
            display_name="Open H3 Decode",
            category=CATEGORY + "/advanced",
            description="Decode saved or freshly sampled H3 latents, join windows, crop and restore source audio.",
            inputs=[
                io.Latent.Input("latent"),
                io.Vae.Input(
                    "vae",
                    lazy=True,
                    tooltip="Full H3 video VAE for standard decoding and low-memory fallback.",
                ),
                decoder_input(),
                io.Boolean.Input(
                    "download_missing",
                    default=False,
                    optional=True,
                    tooltip="Allow fast mode to download the 6.5 GB decoder.",
                ),
            ],
            outputs=[io.Video.Output(display_name="video"), io.Image.Output(display_name="frames")],
        )

    @classmethod
    def check_lazy_status(cls, vae=None, **_):
        # Load Open H3 Models also provides the base. Let Refine Latent check its settings before it runs.
        return ["vae"] if vae is None else []

    @classmethod
    def execute(cls, latent, vae, decoder="standard", download_missing=False):
        pipeline.check_vae(vae)
        bar = Progress(100)

        def report(done):
            bar.update(round(100 * done / len(latent["samples"])))

        with ready("Video ready"):
            return io.NodeOutput(*decode(latent, vae, decoder, download_missing, report))


class OpenH3LoadCheckpoint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3LoadCheckpoint",
            display_name="Load Open H3 Checkpoint",
            category=CATEGORY + "/advanced",
            description="Load a saved refinement from output/open_h3_latents.",
            inputs=[
                io.Combo.Input(
                    "checkpoint",
                    options=["Choose a checkpoint", LATEST_CHECKPOINT, *checkpoints.filenames()],
                    default=LATEST_CHECKPOINT,
                    tooltip="Latest finds the newest file when you queue. Refresh node definitions to list new files.",
                )
            ],
            outputs=[io.Latent.Output(display_name="latent")],
        )

    @classmethod
    def fingerprint_inputs(cls, checkpoint):
        if checkpoint != LATEST_CHECKPOINT:
            return checkpoint
        # The newest file can change between identical runs, even under the same name.
        path = checkpoints.latest()
        return f"{path.name} {path.stat().st_mtime_ns}" if path else None

    @classmethod
    def execute(cls, checkpoint):
        if checkpoint == LATEST_CHECKPOINT:
            path = checkpoints.latest()
            if path is None:
                raise FileNotFoundError(f"No checkpoints found in {checkpoints.directory()}.")
            checkpoint = path.name
            stage(f"Loading {checkpoint}")
        return io.NodeOutput(checkpoints.load(checkpoint))


class OpenH3VideoPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="OpenH3VideoPrompt",
            display_name="Open H3 Video to Prompt",
            category=CATEGORY,
            description="Describe evenly spaced frames locally with a separate, generative Qwen3-VL model.",
            inputs=[
                io.MultiType.Input("draft", [io.Video, io.Image]),
                _model_input("caption_model"),
                io.Int.Input(
                    "frame_count",
                    default=6,
                    min=1,
                    max=16,
                    tooltip="Sample across the entire draft. More images require more memory.",
                ),
                io.Int.Input("max_tokens", default=192, min=32, max=1024, advanced=True),
                io.String.Input(
                    "instruction",
                    default=caption.INSTRUCTION,
                    multiline=True,
                    dynamic_prompts=False,
                    advanced=True,
                ),
            ],
            outputs=[io.String.Output(display_name="prompt"), io.Image.Output(display_name="sampled_frames")],
        )

    @classmethod
    def validate_inputs(cls, caption_model=None):
        return _validate_models(caption_model=caption_model)

    @classmethod
    def execute(cls, draft, caption_model, frame_count, max_tokens, instruction):
        import nodes

        caption_model = _loader_name("text_encoders", caption_model)
        if not folder_paths.get_full_path("text_encoders", caption_model):
            if other := _alternative("text_encoders", _is_caption_model):
                raise FileNotFoundError(f"Missing {caption_model}. Select {other} in caption_model.")
            raise FileNotFoundError("Install a full Qwen3-VL 2B, 4B or 8B model in models/text_encoders.")
        frames = caption.keyframes(draft, frame_count)
        (clip,) = nodes.CLIPLoader().load_clip(caption_model)
        return io.NodeOutput(caption.describe(clip, frames, instruction, max_tokens), frames)
