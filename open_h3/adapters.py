"""Map the released Diffusers factors onto ComfyUI's packed MiniMax H3 model."""

import hashlib
import uuid
from contextlib import nullcontext
from functools import lru_cache, partial
from itertools import pairwise

import torch
from safetensors import safe_open

from .video import FPS, WINDOW
from .weights import FL_HASH, REF_HASH

LARGE_PASS_TOKENS = 80_000
BLOCKS = 50


@lru_cache(maxsize=1)
def _lora_classes():
    from comfy.weight_adapter.base import WeightAdapterBase

    class _FastLoRA(WeightAdapterBase):
        """In-place LoRA application without allocating full-matrix temporaries."""

        name = "open_h3_lora"

        def __init__(self, loaded_keys, weights):
            self.loaded_keys = loaded_keys
            self.weights = weights

        def calculate_weight(
            self,
            weight,
            key,
            strength,
            strength_model,
            offset,
            function,
            intermediate_dtype=torch.float32,
            original_weight=None,
        ):
            if not strength:
                return weight
            up, down = self.weights
            up = up.to(device=weight.device, dtype=weight.dtype)
            down = down.to(device=weight.device, dtype=weight.dtype)
            if up.ndim > 2:
                up = up.flatten(start_dim=1)
            if down.ndim > 2:
                down = down.flatten(start_dim=1)
            return weight.addmm_(up, down, alpha=strength)

    class _SwappedFastLoRA(_FastLoRA):
        """Single-transfer mlp.fc1 adapter swapping Diffusers [value, gate] to [gate, value]."""

        name = "open_h3_lora_swapped"

        def calculate_weight(
            self,
            weight,
            key,
            strength,
            strength_model,
            offset,
            function,
            intermediate_dtype=torch.float32,
            original_weight=None,
        ):
            if not strength:
                return weight
            up, down = self.weights
            up = up.to(device=weight.device, dtype=weight.dtype)
            down = down.to(device=weight.device, dtype=weight.dtype)
            half = weight.shape[0] // 2
            weight[:half].addmm_(up[half:], down, alpha=strength)
            weight[half:].addmm_(up[:half], down, alpha=strength)
            return weight

    return _FastLoRA, _SwappedFastLoRA


def _file_signature(path):
    info = path.stat()
    return (str(path), info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def check_base(model, ic):
    dit = model.get_model_object("diffusion_model")
    expected, other = ("ref2va", "fl2va") if ic else ("fl2va", "ref2va")
    model_name = f"the pruned MiniMax H3 {expected.upper()} video model, e.g. minimax_h3_{expected}_pruned_int8_convrot.safetensors."
    message = f"Load {model_name}"
    if (
        not getattr(dit, "use_adaln_curves", False)
        or len(dit.blocks) != BLOCKS
        or dit.audio_latents_dim != 32
        or dit.final_layer.pdd_steps != 1
        or tuple(dit.adaln_t_table.shape) != (1025, 8)
    ):
        raise ValueError(message)
    digest = hashlib.sha256(dit.adaln_t_table.detach().float().cpu().numpy().tobytes()).hexdigest()
    if digest == (REF_HASH if ic else FL_HASH):
        return
    if digest == (FL_HASH if ic else REF_HASH):
        node = "Open H3 Regenerate 2K (2 or 3 steps)" if ic else "Open H3 Regenerate 2K IC (up3, up4 or hf8)"
        raise ValueError(f"The loaded base is {other.upper()}. Use it with {node}, or load {model_name}")
    raise ValueError("The base model has the wrong H3 time curve. " + message)


def targets(root, rows):
    """Yield destination linear, source row slice, destination row offset."""
    root = root.removeprefix("transformer.").replace("transformer_blocks.", "blocks.")
    root = root.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
    name = "diffusion_model." + root
    for i, tag in enumerate(("to_q", "to_k", "to_v")):
        if name.endswith(".attn." + tag):
            yield name[:-4] + "qkv_proj", slice(None), (0, rows * i, rows)
            return
    if name.endswith(".ff.net.0.proj"):
        # Diffusers stores [value, gate], ComfyUI's SwiGLU takes [gate, value].
        name = name.removesuffix("ff.net.0.proj") + "mlp.fc1"
        half = rows // 2
        yield name, slice(half, None), (0, 0, half)
        yield name, slice(None, half), (0, half, half)
        return
    yield name.replace(".attn.to_out.0", ".attn.out_proj").replace(".ff.net.2", ".mlp.fc2"), slice(None), None


def add_lora(model, file, rank, strength=1.0, *, skip_adaln=False):
    fast_lora, swapped_lora = _lora_classes()

    patches = {}
    roots = [key.removesuffix(".lora_A.weight") for key in file.keys() if key.endswith(".lora_A.weight")]
    expected = 258 if rank == 64 else 312
    if len(roots) != expected:
        raise ValueError(f"Unexpected adapter layout, need {expected} H3 LoRA pairs, found {len(roots)}.")
    for root in roots:
        if skip_adaln and rank == 64 and root.endswith(".adaln_proj.linear"):
            a_shape = file.get_slice(root + ".lora_A.weight").get_shape()
            b_shape = file.get_slice(root + ".lora_B.weight").get_shape()
            if a_shape[0] != rank or b_shape[1] != rank:
                raise ValueError(f"Expected a rank-{rank} Open H3 adapter at {root}.")
            weight = model.get_model_object(root + ".weight")
            if a_shape[1] != weight.shape[1] or weight.shape[0] != b_shape[0]:
                raise ValueError(f"Adapter shape mismatch for {root}.weight.")
            continue
        a = file.get_tensor(root + ".lora_A.weight")
        b = file.get_tensor(root + ".lora_B.weight")
        if a.shape[0] != rank or b.shape[1] != rank:
            raise ValueError(f"Expected a rank-{rank} Open H3 adapter at {root}.")
        if rank != 64 and root.endswith(".ff.net.0.proj"):
            # Keep Diffusers [value, gate] as one zero-copy patch so lora_A transfers once per block.
            mapped = (
                "diffusion_model."
                + root.removeprefix("transformer.")
                .replace("transformer_blocks.", "blocks.")
                .replace("token_refiner.refiner_blocks.", "token_refiner.blocks.")
                .removesuffix("ff.net.0.proj")
                + "mlp.fc1.weight"
            )
            weight = model.get_model_object(mapped)
            if a.shape[1] != weight.shape[1] or weight.shape[0] != b.shape[0] or b.shape[0] % 2:
                raise ValueError(f"Adapter shape mismatch for {mapped}.")
            if mapped in patches:
                raise ValueError(f"Overlapping H3 LoRA target {mapped}.")
            patches[mapped] = swapped_lora(set(), (b, a))
            continue
        for layer, subset, offset in targets(root, b.shape[0]) if rank != 64 else [(root, slice(None), None)]:
            name = layer + ".weight"
            weight = model.get_model_object(name)
            up = b[subset]
            if (
                a.shape[1] != weight.shape[1]
                or (offset is None and weight.shape[0] != up.shape[0])
                or (offset is not None and (offset[1] + offset[2] > weight.shape[0] or offset[2] != len(up)))
            ):
                raise ValueError(f"Adapter shape mismatch for {name}.")
            key = (name, offset) if offset is not None else name
            if key in patches:
                raise ValueError(f"Overlapping H3 LoRA target {key}.")
            patches[key] = fast_lora(set(), (up, a))
    loaded = model.add_patches(patches, strength_patch=strength)
    if len(loaded) != len(patches):
        raise ValueError(f"ComfyUI only accepted {len(loaded)} of {len(patches)} H3 patches.")


def curve_at(table, times):
    u = times.clamp(0, 1) * (table.shape[0] - 1)
    i = u.long().clamp(max=table.shape[0] - 2)
    return torch.lerp(table[i], table[i + 1], (u - i).unsqueeze(-1))


def project_video(linear, rows, width, dtype, chunk_size=8192):
    """Perform H3's FP32 input projection, storing only the cast result."""
    output = rows.new_empty((len(rows), width), dtype=dtype)
    for start in range(0, len(rows), chunk_size):
        part = slice(start, start + chunk_size)
        output[part].copy_(linear(rows[part]))
    return output


def _collapse_sharp_projections(file, scale=1.0):
    merged = "transformer.transformer_blocks.0.adaln_proj.linear.curve_A.weight" in file.keys()
    template = (
        "transformer.transformer_blocks.{}.adaln_proj.linear.curve"
        if merged
        else "diffusion_model.blocks.{}.adaln_proj.linear.lora"
    )
    rows = file.get_slice(template.format(0) + "_B.weight").get_shape()[0]
    result = torch.empty((BLOCKS, rows, 8), dtype=torch.float32)
    for i, block in enumerate(result):
        prefix = template.format(i)
        a = file.get_tensor(prefix + "_A.weight").float()
        if scale != 1.0:
            a.mul_(scale)
        b = file.get_tensor(prefix + "_B.weight").float()
        torch.mm(b, a, out=block)
    return result


def sharp_projections(path, *, scale=1.0):
    # Collapse each 8 -> 64 -> 96768 AdaLN curve branch once instead of patching
    # 620 MB of rank-64 LoRA weights onto 8-column layers on every step.
    with safe_open(path, framework="pt") as file:
        return _collapse_sharp_projections(file, scale=scale)


def pair_rows(pairs, sigmas):
    # The conditioning rows stay at their current time. Generated video
    # and text travel to the endpoint of this particular HyperFlow interval.
    query = [(1 - s, 1 - n) for s, n in pairwise(sigmas)] + [(0.999, 0.999), (1.0, 1.0)]
    distance = (torch.tensor(query)[:, None] - pairs.float()).abs().amax(dim=-1)
    error, rows = distance.min(dim=1)
    if (error > 1e-5).any():
        raise ValueError("HyperFlow is missing a required Ref2VA time pair. Use the 8-step WanGP adapter.")
    return rows


def fit_silence(audio, frames):
    """Match H3's 40 Hz audio clock while keeping the encoded boundary transients."""
    length = round(frames * 40 / FPS)
    n = audio.shape[-1]
    if n == length:
        return audio
    if length < n:
        return torch.cat([audio[..., : length // 2], audio[..., -(length - length // 2) :]], dim=-1)
    mid = n // 2
    pad = audio[..., mid : mid + 1].expand(*audio.shape[:-1], length - n)
    return torch.cat([audio[..., :mid], pad, audio[..., mid:]], dim=-1)


class Refinement:
    """Patcher-local AdaLN corrections + fixed encoded silence for every call."""

    projections = None

    def __init__(self, model, paths, sigmas, sharp, on_block=None, frames=WINDOW):
        from comfy.patcher_extension import WrappersMP

        self.sigmas = sigmas
        self.on_block = on_block
        self.ic = "ic" in paths
        self.large = False
        self.blocks = self.final = None
        self.projections = None
        base_uuid = getattr(model, "patches_uuid", None)
        with safe_open(paths["silence"], framework="pt") as file:
            audio = file.get_tensor("audio_latents").transpose(0, 1).unsqueeze(0).float()
            self.silence = fit_silence(audio, frames)

        if self.ic:
            with safe_open(paths["hyperflow"], framework="pt") as file:
                prefix = "hyperflow_adaln.ref2va."
                if prefix + "pairs" not in file.keys():
                    raise ValueError(
                        "This HyperFlow file lacks the pruned Ref2VA corrections. Use the WanGP 8-step file."
                    )
                self.rows = pair_rows(file.get_tensor(prefix + "pairs"), sigmas)
                self.offsets = file.get_tensor(prefix + "blocks")
                self.head = file.get_tensor(prefix + "final")
                add_lora(model, file, 256)
            if sharp:
                # Ref2VA uses the exact native time curve used to train LMS.
                # Collapse the 50 AdaLN curve branches (620 MB as rank-64 LoRA)
                # into embed() instead of patching 8-column layers on every step.
                with safe_open(paths["sharp"], framework="pt") as file:
                    add_lora(model, file, 64, sharp, skip_adaln=True)
                    self.projections = _collapse_sharp_projections(file, scale=sharp)
        else:
            data = paths["curve"].read_bytes()
            if hashlib.sha256(data).hexdigest() != REF_HASH:
                raise ValueError("Incorrect LMS Sharp table. Use the Ref2VA adaln_t_table.bin.")
            self.table = torch.frombuffer(bytearray(data), dtype=torch.float32).view(1025, 8)
            self.projections = sharp_projections(paths["sharp"])

        with safe_open(paths["ic" if self.ic else "standard"], framework="pt") as file:
            add_lora(model, file, 384 if self.ic else 576)

        if isinstance(base_uuid, uuid.UUID):
            weight_keys = ("hyperflow", "ic", *(("sharp",) if sharp else ())) if self.ic else ("standard",)
            signature = (
                self.ic,
                float(sharp) if self.ic else 0.0,
                tuple(_file_signature(paths[k]) for k in weight_keys),
            )
            model.patches_uuid = uuid.uuid5(base_uuid, repr(signature))

        # Use ComfyUI object patches on the clone. No global hooks or changes
        # to the user's original checkpoint, even when a run is interrupted.
        key = "diffusion_model._time_embedding"
        self.original_embed = model.get_model_object(key)
        model.add_object_patch(key, self.embed)
        key = "diffusion_model.video_patch_proj.forward"
        self.video_linear = model.get_model_object(key)
        self.hidden_size = model.get_model_object("diffusion_model.hidden_size")
        model.add_object_patch(key, self.video_projection)
        for i in range(BLOCKS + int(self.ic)):
            layer = f"blocks.{i}" if i < BLOCKS else "final_layer"
            name = f"diffusion_model.{layer}.adaln_proj.linear.forward"
            model.add_object_patch(name, partial(self.project, model.get_model_object(name), i))
        model.add_wrapper(WrappersMP.DIFFUSION_MODEL, self.forward)

    def video_projection(self, rows):
        # Native H3 converts this FP32 projection to the context dtype. At
        # 2K IC the intermediate alone occupies 3.67 GB and can stay reserved
        # across steps when smaller tensors reuse part of its allocation.
        if len(rows) <= LARGE_PASS_TOKENS:
            return self.video_linear(rows)
        return project_video(self.video_linear, rows, self.hidden_size, self.context_dtype)

    def embed(self, unique_t, device, dtype):
        if self.large:
            # Packing the reference and target releases several large video
            # buffers just before attention requests a contiguous workspace.
            import comfy.model_management as mm

            mm.soft_empty_cache()
        times = torch.as_tensor(unique_t, dtype=torch.float32)
        result = self.original_embed(unique_t, device, dtype)
        if self.ic:
            # The native model includes the usual audio time in its unique
            # list even though no segment uses it once audio is pinned.
            i = self.step
            index = torch.where(
                times >= 0.99999, self.rows[-1], torch.where(times >= 0.99899, self.rows[-2], self.rows[i])
            )
            blocks = self.offsets.index_select(1, index)
            if self.projections is not None:
                coords = result.detach().float().cpu()
                blocks = (coords @ self.projections.transpose(1, 2)).add_(blocks)
            self.blocks = blocks.to(device)
            self.final = self.head.index_select(0, index).to(device)
        else:
            coords = curve_at(self.table, times)
            self.blocks = (coords @ self.projections.transpose(1, 2)).to(device)
        return result

    def project(self, linear, i, x):
        if i < BLOCKS and self.on_block:
            self.on_block(self.step, i)
        delta = self.blocks[i] if i < BLOCKS else self.final
        value = linear(x)
        return value + delta.to(value.dtype)

    def forward(self, executor, x, timestep, context, transformer_options, **kwargs):
        sigma = float(timestep.flatten()[0]) / 1000
        self.step = min(range(len(self.sigmas) - 1), key=lambda i: abs(self.sigmas[i] - sigma))
        if abs(self.sigmas[self.step] - sigma) > 1e-5:
            raise ValueError(f"Unexpected H3 timestep {sigma}. Remove external sampler or shift patches.")
        # This wrapper runs inside H3's audio scale conversion. A zero mask
        # sets the audio row time to 1. No generated audio enters the output.
        audio = self.silence.to(x[1])
        kwargs["audio_denoise_mask"] = audio.new_zeros(1, 1, *audio.shape[2:])
        self.context_dtype = context.dtype if context is not None else x[0].dtype
        self.large = x[0].shape[-3:].numel() // 4 > LARGE_PASS_TOKENS
        allocation_context = nullcontext()
        if self.large:
            import comfy.model_management as mm
            import comfy.model_prefetch as prefetch

            # Avoid reusing the previous attention workspace to pack a new
            # sequence. A live view would pin the entire allocation.
            mm.soft_empty_cache()
            allocation_context = prefetch.pause_malloc_graph()
            transformer_options = {**transformer_options, "prefetch_dynamic_vbars": False}
        try:
            with allocation_context:
                return executor([x[0], audio], timestep, context, transformer_options, **kwargs)
        finally:
            self.blocks = self.final = None
