"""Render through ComfyUI's own H3 classes on CPU, using tiny models with random weights.

The unit tests replace ComfyUI with stand-ins, and check.py never samples. This catches a ComfyUI
release that renames or reshapes something the pack patches. It says nothing about image quality,
GPU memory handling or the text encoder's network, which is the one part replaced here.
"""

import argparse
import hashlib
import sys
import tempfile
import time
from contextlib import contextmanager
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HIDDEN = 64
FRAMES = 130  # Longer than one 124-frame window.
SOURCE = (64, 32)
CANVAS = (96, 64)
OUTPUT = (96, 48)  # Shorter than the canvas, like 1080p, so the decoder has to restore the frame size.
# Diffusers layer: (ComfyUI layer, how many Diffusers layers it packs)
DIFFUSERS = {
    "attn.to_q": ("attn.qkv_proj", 3),
    "attn.to_k": ("attn.qkv_proj", 3),
    "attn.to_v": ("attn.qkv_proj", 3),
    "attn.to_out.0": ("attn.out_proj", 1),
    "ff.net.0.proj": ("mlp.fc1", 1),
    "ff.net.2": ("mlp.fc2", 1),
}
NATIVE = {n: (n, 1) for n in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "adaln_proj.linear")}


def randomize(module):
    with torch.no_grad():
        for weight in module.parameters():
            weight.normal_(0, 0.02)
    return module


def build_transformer():
    import comfy.model_base
    import comfy.model_patcher
    import comfy.supported_models

    config = comfy.supported_models.MiniMaxH3(
        {
            "image_model": "minimax_h3",
            "hidden_size": HIDDEN,
            "num_attention_heads": 1,
            "ffn_hidden_size": 96,
            "time_embed_dim": 8,
            "adaln_curve_grid": 1025,
            "dtype": torch.float32,
        }
    )
    model = comfy.model_base.MiniMaxH3(config, device="cpu")
    dit = randomize(model.diffusion_model)
    dit.adaln_t_table.normal_()
    dit.rope.inv_freq.copy_(10000 ** -(torch.arange(16) / 16))
    cpu = torch.device("cpu")
    return comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)


def lora(dit, prefix, layers, names, rank):
    tensors = {}
    for source, native in layers:
        modules = dict(dit.get_submodule(native).named_modules())
        for name, (target, packed) in names.items():
            if target not in modules:
                continue  # The token refiner has no AdaLN.
            rows, columns = modules[target].weight.shape
            tensors[f"{prefix}{source}.{name}.lora_A.weight"] = torch.randn(rank, columns) * 0.01
            tensors[f"{prefix}{source}.{name}.lora_B.weight"] = torch.randn(rows // packed, rank) * 0.01
    return tensors


def write_models(root, dit):
    """Write every file the pack loads, in the layout of the released files."""
    from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    from comfy.ops import disable_weight_init

    from open_h3 import pipeline

    diffusers = [(f"transformer_blocks.{i}", f"blocks.{i}") for i in range(50)]
    diffusers += [(f"token_refiner.refiner_blocks.{i}", f"token_refiner.blocks.{i}") for i in range(2)]
    native = [(name, name) for _, name in diffusers]

    pairs = [[1 - now, 1 - after] for now, after in pairwise(pipeline.schedule("hf8"))]
    pairs += [[0.999, 0.999], [1.0, 1.0]]
    hyperflow = lora(dit, "transformer.", diffusers, DIFFUSERS, 256)
    for name, value in {
        "pairs": torch.tensor(pairs),
        "blocks": torch.randn(50, len(pairs), len(dit.blocks[0].adaln_proj.linear.weight)) * 0.01,
        "final": torch.randn(len(pairs), len(dit.final_layer.adaln_proj.linear.weight)) * 0.01,
    }.items():
        hyperflow["hyperflow_adaln.ref2va." + name] = value

    upscaler = MiniMaxH3LatentUpscaler(
        channels=32, in_blocks=2, out_blocks=2, dtype=torch.float32, operations=disable_weight_init
    )
    pruned = set()  # The encoder's width is fixed. Dropping its optional blocks keeps this quick.
    files = {
        "loras": {
            "standard": lora(dit, "transformer.", diffusers, DIFFUSERS, 576),
            "ic": lora(dit, "transformer.", diffusers, DIFFUSERS, 384),
            "hyperflow": hyperflow,
            "sharp": lora(dit, "diffusion_model.", native, NATIVE, 64),
            "silence": {"audio_latents": torch.randn(2, 32, 207)},
        },
        "latent_upscale_models": {"upscaler": randomize(upscaler).state_dict()},
        "vae": {
            "video_vae": randomize(MiniMaxH3VideoVAE(num_layers=1, encoder_kept_blocks=pruned)).state_dict(),
            "fast_vae": randomize(
                MiniMaxH3VideoVAE(num_layers=1, encoder_kept_blocks=pruned, noncausal_decoder=True)
            ).state_dict(),
        },
    }
    paths = {"curve": root / "curve.bin"}
    paths["curve"].write_bytes(dit.adaln_t_table.numpy().tobytes())
    for folder, group in files.items():
        (root / folder).mkdir()
        for key, tensors in group.items():
            paths[key] = root / folder / f"{key}.safetensors"
            save_file({name: t.contiguous() for name, t in tensors.items()}, paths[key])
    return paths


class TextEncoder:
    """ComfyUI's real H3 tokenizer, with random embeddings in place of the 32B network."""

    def __init__(self):
        from comfy.text_encoders.minimax import MiniMaxH3Tokenizer

        self.tokenizer = MiniMaxH3Tokenizer()

    def tokenize(self, text, **kwargs):
        return self.tokenizer.tokenize_with_weights(text, **kwargs)

    def encode_from_tokens_scheduled(self, tokens):
        ((entries,),) = tokens.values()
        # Vision entries carry their frames in a dictionary. ComfyUI tags those tokens as 0.
        tags = torch.tensor([int(not isinstance(entry[0], dict)) for entry in entries])
        return [[torch.randn(1, len(entries), 5120), {"minimax_token_tags": tags}]]


def check_lora_layout(model, path):
    """ComfyUI must put each Diffusers factor in the right rows of its packed layers."""
    from open_h3 import adapters

    patched = model.clone()
    block = model.model.diffusion_model.blocks[7]
    before = {name: block.get_submodule(name).weight.clone() for name in ("attn.qkv_proj", "mlp.fc1")}
    with safe_open(path, framework="pt") as file:
        adapters.add_lora(patched, file, 576)

        def delta(name):
            root = f"transformer.transformer_blocks.7.{name}.lora_"
            return file.get_tensor(root + "B.weight") @ file.get_tensor(root + "A.weight")

        expected = {"attn.qkv_proj": torch.cat([delta("attn.to_" + letter) for letter in "qkv"])}
        value, gate = delta("ff.net.0.proj").chunk(2)
        expected["mlp.fc1"] = torch.cat([gate, value])
    patched.patch_model()
    try:
        for name, change in expected.items():
            torch.testing.assert_close(block.get_submodule(name).weight, before[name] + change)
    finally:
        patched.unpatch_model()


def check_vae_shortcuts(vae):
    """The pack skips chunks it does not need. The result has to match the full pass."""
    from open_h3 import decode, video

    # A mismatch falls back to the full decode, so users would only notice slower renders.
    assert video.is_standard_h3_vae(vae), "ComfyUI's H3 VAE no longer matches the pack's faster path"
    latent = torch.randn(1, 24, 37, 2, 2)
    full = vae.decode(latent)[0]
    for lo, hi in ((0, 50), (13, 90), (53, 124), (100, 117)):  # Frame 53 blends two chunks.
        part, offset, minimum = decode._standard_decode_slice(vae, latent, 124, 124, lo, hi)
        frames = vae.decode(part)[0]
        assert part.shape[2] < 37 and len(frames) >= minimum, (lo, hi)
        torch.testing.assert_close(frames[lo - offset : hi - offset], full[lo:hi])
    # Large enough to need several tiles, like every real output size.
    for tokens in (2, 7):
        latent, seen = torch.randn(1, 24, tokens, 32, 32), []
        with decode._tile_progress(vae, latent.shape, 1, seen.append):
            vae.decode(latent)
        assert len(seen) > 2 and seen == sorted(set(seen)) and 1 < seen[0] and seen[-1] == 2, seen
    assert not vae.first_stage_model.decoder._forward_hooks
    pixels = torch.rand(124, 32, 32, 3)
    pixels[40:] = pixels[39]
    torch.testing.assert_close(video.encode_video(vae, pixels, 40), vae.encode(pixels))


def write_clip(path, rate, size, count, *, rotation=0, uneven=False, options=None, container=None):
    import av
    import numpy as np

    with av.open(str(path), "w", options=container or {}) as output:
        stream = output.add_stream("libx264", rate=rate)
        (stream.width, stream.height), stream.pix_fmt = size, "yuv420p"
        # By default, a long way between keyframes with reordered frames.
        stream.options = options or {"g": "250", "bf": "3"}
        track = output.add_stream("aac", rate=48000)
        if rotation:
            stream.set_display_rotation(rotation)
        texture = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        stream.codec_context.time_base = Fraction(1, 90000)
        step = 90000 / rate
        for i in range(count):
            frame = av.VideoFrame.from_ndarray(np.roll(texture, 3 * i, 1), format="rgb24")
            frame.pts = round(i * step) + (i % 5) * 300 * uneven
            frame.time_base = Fraction(1, 90000)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
        wave = np.sin(np.arange(int(count / rate * 48000)) / 20).astype(np.float32)
        sound = av.AudioFrame.from_ndarray(wave[None], format="fltp", layout="mono")
        sound.rate = 48000
        output.mux(track.encode(sound))
        output.mux(track.encode())


def check_long_files(root):
    """A clip read in parts has to match ComfyUI's full read frame for frame."""
    import av
    import comfy.model_management as mm
    import numpy as np
    from comfy_api.latest import InputImpl

    from open_h3 import video

    ntsc = Fraction(30000, 1001)
    for name, trim, clip in (
        ("ntsc.mp4", (0, 0), {"rate": ntsc, "size": (320, 180), "count": 310}),
        ("ntsc.mp4", (1.7, 6.3), None),
        ("phone.mp4", (-7, 0), {"rate": Fraction(60), "size": (320, 180), "count": 500, "rotation": 90}),
        ("uneven.mkv", (0.4, 0), {"rate": Fraction(24), "size": (322, 182), "count": 260, "uneven": True}),
        ("uneven.mkv", (0.4, 60), None),  # Trimmed past the end, where ComfyUI can't count Matroska frames.
        ("stream.ts", (0, 0), {"rate": Fraction(25), "size": (320, 180), "count": 260}),
    ):
        path = root / name
        if clip:
            write_clip(path, **clip)
        for crop in (None, (32, 16, 128, 96)):
            source = InputImpl.VideoFromFile(str(path), start_time=trim[0], duration=trim[1], crop=crop)
            full = video.Draft.read(source, True)
            assert isinstance(full.frames, torch.Tensor)
            with patch.object(mm, "get_free_memory", return_value=full.frames.numel() * 4):
                parts = video.Draft.read(source, True)
            # ComfyUI can't seek reliably in a transport stream, so the pack reads those in full.
            assert isinstance(parts.frames, torch.Tensor if name == "stream.ts" else video.FileFrames), name
            assert parts.frames.shape == full.frames.shape
            assert parts.fps == full.fps and torch.equal(parts.audio["waveform"], full.audio["waveform"])
            for start in video.window_starts(full.count):
                expected = full.window(start, (96, 64))
                assert torch.equal(parts.window(start, (96, 64)), expected), (name, trim, crop, start)
    # Frames shown just before a keyframe can be decoded after it, and MP4 seeks past them. Cut at every frame.
    # Joined clips can show frames out of order, and ComfyUI stops a part at the first one past its end.
    path = root / "out_of_order.mkv"
    order = [*range(40), 44, 41, 42, 43, 40, *range(45, 90)]
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mjpeg", rate=24)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "yuvj420p"
        for i in range(len(order)):
            frame = av.VideoFrame.from_ndarray(np.full((32, 64, 3), 2 * i, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                packet.dts, packet.pts = i, order[i] + 5  # A file can't show a frame before it's decoded.
                output.mux(packet)
    source = InputImpl.VideoFromFile(str(path))
    full = source.get_components().images
    for count in (2, 3, 8, 30, len(full)):
        with patch.object(video, "part_count", return_value=count):
            frames = video.Draft.read(source, False).frames
        assert torch.equal(frames[:, ..., :3], full), ("out_of_order", count)
    # Intra refresh has few clean places to start. A cut anywhere else returns damaged frames.
    for name, options, container in (
        ("open_gop.mp4", {"x264-params": "open-gop=1:keyint=12:bframes=3"}, {}),
        ("fragmented.mp4", {"g": "12", "bf": "3"}, {"movflags": "frag_keyframe+empty_moov"}),
        ("intra_refresh.mp4", {"x264-params": "intra-refresh=1:keyint=12:bframes=0"}, {}),
    ):
        path = root / name
        write_clip(path, Fraction(24), (320, 180), 40, options=options, container=container)
        source = InputImpl.VideoFromFile(str(path))
        full = source.get_components().images
        for count in (3, 4, len(full)):
            with patch.object(video, "part_count", return_value=count):
                frames = video.Draft.read(source, False).frames
            assert torch.equal(frames[:, ..., :3], full), (name, count)
            assert isinstance(frames, video.FileFrames) or name == "intra_refresh.mp4", (name, count)


@contextmanager
def every_patch_is_called():
    """ComfyUI accepts a patch for a name that no longer exists, so check that it uses each one."""
    from comfy.model_patcher import ModelPatcher

    add_object_patch = ModelPatcher.add_object_patch
    added, called = set(), set()

    def add(patcher, name, function):
        if not name.startswith("diffusion_model."):
            return add_object_patch(patcher, name, function)
        added.add(name)

        def record(*args, **kwargs):
            called.add(name)
            return function(*args, **kwargs)

        return add_object_patch(patcher, name, record)

    with patch.object(ModelPatcher, "add_object_patch", add):
        yield
    assert added and added == called, f"ComfyUI never called {sorted(added - called)}"


def render(model, vae, sampler, **settings):
    from comfy_api.latest import InputImpl, Types

    from open_h3 import pipeline
    from open_h3.video import shared_latents

    waveform = torch.rand(1, 2, FRAMES * 2000)
    draft = InputImpl.VideoFromComponents(
        Types.VideoComponents(
            images=torch.rand(FRAMES, SOURCE[1], SOURCE[0], 3),
            audio={"waveform": waveform, "sample_rate": 48000},
            frame_rate=24,
        )
    )
    prompt = "A bird on a branch."
    with every_patch_is_called():
        video, frames, latent = pipeline.run(
            draft, model, TextEncoder(), vae, prompt, "768p", "auto", sampler, 7, False, **settings
        )
    assert tuple(frames.shape) == (FRAMES, OUTPUT[1], OUTPUT[0], 3), frames.shape
    assert torch.isfinite(frames).all() and 0 <= frames.min() < frames.max() <= 1
    result = video.get_components()
    assert result.frame_rate == 24 and torch.equal(result.audio["waveform"], waveform)
    starts, windows = latent["open_h3_window_starts"], latent["samples"]
    for index in range(1, len(starts)):
        # ComfyUI has to leave the frames carried over from the previous window alone, and refine the rest.
        shared = shared_latents(*starts[index - 1 : index + 1])
        torch.testing.assert_close(windows[index, :, :shared], windows[index - 1, :, -shared:])
        assert not torch.allclose(windows[index, :, shared:], windows[index - 1, :, shared:])
    return len(starts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui", type=Path, required=True, help="ComfyUI folder")
    parser.add_argument("--pack", type=Path, default=Path(__file__).resolve().parents[2], help="Pack folder")
    args = parser.parse_args()
    sys.path[:0] = [str(args.comfyui.resolve()), str(args.pack.resolve())]
    # ComfyUI reads its own command line on import.
    sys.argv = [sys.argv[0], "--cpu"]

    import comfy.options

    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import folder_paths
    import nodes

    from open_h3 import adapters, pipeline, weights

    torch.manual_seed(0)
    model = build_transformer()
    dit = model.model.diffusion_model
    original = {name: value.clone() for name, value in dit.state_dict().items()}
    table = hashlib.sha256(dit.adaln_t_table.numpy().tobytes()).hexdigest()
    # Windows cannot delete files that a loaded model still maps.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, torch.inference_mode():
        root = Path(folder)
        paths = write_models(root, dit)
        for category in ("latent_upscale_models", "vae"):
            folder_paths.add_model_folder_path(category, str(root / category))
        folder_paths.set_output_directory(folder)
        folder_paths.set_temp_directory(folder)
        vae = nodes.VAELoader().load_vae(paths["video_vae"].name)[0]

        def installed(keys, *_args, **_kwargs):
            return {key: paths[key] for key in keys}, {}

        def timed(label, check, *values, **settings):
            start = time.perf_counter()
            result = check(*values, **settings)
            print(f"{label}: passed in {time.perf_counter() - start:.1f} s", flush=True)
            return result

        with (
            patch.dict(pipeline.TARGETS, {"768p": (*CANVAS, OUTPUT[1])}),
            patch.dict(pipeline.DRAFTS, {"576p": SOURCE, "384p": SOURCE}),
            patch.multiple(adapters, FL_HASH=table, REF_HASH=table),
            patch.multiple(weights, plan_install=installed, file_status=lambda *_a, **_k: "Verified"),
        ):
            timed("LoRA layout", check_lora_layout, model, paths["standard"])
            timed("VAE shortcuts", check_vae_shortcuts, vae)
            timed("Long files read in parts", check_long_files, root)
            settings = {"long_video": "windows", "motion_guidance": 0.5}
            passes = timed("FL2VA, windows, motion guidance", render, model, vae, "3 steps", **settings)
            assert passes == 2, passes
            settings = {"long_video": "single pass", "decoder": "fast"}
            # Take the memory-saving path for 2K and larger passes, whatever the size.
            with (
                patch.object(adapters, "LARGE_PASS_TOKENS", 0),
                patch.object(pipeline, "LARGE_PASS_TOKENS", 0),
            ):
                passes = timed("Ref2VA IC, single pass, fast decoder", render, model, vae, "up3", **settings)
            assert passes == 1, passes
        mm.unload_all_models()
        for name, value in dit.state_dict().items():
            assert torch.equal(value, original[name]), f"A render changed the base model's {name}"


if __name__ == "__main__":
    main()
