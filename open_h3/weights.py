"""Pinned model downloads. Can also be run outside ComfyUI."""

import argparse
import errno
import hashlib
import json
import logging
import os
import shutil
import ssl
import time
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

IC = "Efficient-Large-Model/Open-H3-Regenerate-2K-IC/resolve/54a7104b204fb46486cf85c2f600942118186d57"
WANGP = "DeepBeepMeep/MiniMax-H3/resolve/cabb35546bb6bbe41b9ceaae5a19cf5bbf861e66/loras"
COMFY = "Comfy-Org/MiniMax-H3/resolve/e5eb578a89295337b8ff433a035929ce0279e0b6"
REF = f"{COMFY}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
REF_HASH = "c02a6c11888297688c1e6278185ea1f947023acfc69f9003bbcdcec9a229a8e7"
FL_HASH = "ac8727cdec52137c73878d004de5bd2a0e19227e8311e29ab3b68f328310e34e"


# Seconds to wait before each attempt after a dropped connection. New bytes start the list over.
RETRY_DELAYS = (2, 5, 15, 30, 60)
TIMEOUT = 30


class ChecksumMismatch(ValueError):
    """A complete read of an installed model did not match its pinned digest."""


class IncompleteDownload(OSError):
    """The server closed the connection before sending the whole file."""


@dataclass(frozen=True)
class Asset:
    path: str
    size: int
    sha256: str
    category: str = "loras"

    @property
    def name(self):
        return self.path.split("/")[-1]

    @property
    def url(self):
        return "https://huggingface.co/" + self.path


ASSETS = {
    "fl2va": Asset(
        f"{COMFY}/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        20970379616,
        "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
        "diffusion_models",
    ),
    "ref2va": Asset(
        REF,
        20970379616,
        "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
        "diffusion_models",
    ),
    "nvfp4": Asset(
        f"{COMFY}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        15687142551,
        "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
        "text_encoders",
    ),
    "int8": Asset(
        f"{COMFY}/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        27141342152,
        "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923",
        "text_encoders",
    ),
    "caption": Asset(
        "Comfy-Org/Qwen3-VL/resolve/6676014092425d9eb192d4f2974b5f04d5d6ca02/"
        "text_encoders/qwen3vl_4b_bf16.safetensors",
        8875719384,
        "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
        "text_encoders",
    ),
    "video_vae": Asset(
        f"{COMFY}/vae/minimax_h3_video_vae_fp16.safetensors",
        5207808496,
        "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522",
        "vae",
    ),
    "fast_vae": Asset(
        "Efficient-Large-Model/Open-H3-Regenerate-2K/resolve/50c09cf1df5f9262b9279868c1c666bd5fe3476b/"
        "vae_fast/fast_h3_vae_noncausal_24l.safetensors",
        6471256328,
        "8658f1e85b5997c4ba716406a2f148bfa36cf97d4d5fcd402c7bd341f54e77a1",
        "vae",
    ),
    "standard": Asset(
        f"{WANGP}/open_h3_regenerate_2k_lora.safetensors",
        6226267200,
        "c92515b0e9d15f0593dd8bdb66dd7080de2bd02a2258b29abe749440a6c3b5c3",
    ),
    "ic": Asset(
        f"{WANGP}/open_h3_regenerate_2k_ic_lora_bf16.safetensors",
        4150873216,
        "bcd6794d3028972e6adcd9f157fa0fdaa1b43b70fb7da889c3e6914e900cc571",
    ),
    "hyperflow": Asset(
        f"{WANGP}/minimax_h3_hyperflow_8step_lora_bf16.safetensors",
        2941847408,
        "2b20b985178d4a2725ce2d9b60dbad8d7b9ec0b1e52f80585084237ad9d07e99",
    ),
    "sharp": Asset(
        f"{IC}/lora/minimax_h3_lms_v1.0_r64.safetensors",
        1239664536,
        "16f3195bc6bffa431c0598dc2031e520ba058b4fcbc9f104db9e3fdfdeacf60c",
    ),
    "silence": Asset(
        f"{IC}/assets/silence_audio_124f.safetensors",
        26768,
        "dc90d8b8505f7160110b4122fb78348b232877e2928f7049c6833dcebde3f18c",
    ),
    "curve": Asset("adaln_t_table.bin", 1025 * 8 * 4, REF_HASH),
    "upscaler": Asset(
        f"{IC}/latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
        690592992,
        "4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6",
        "latent_upscale_models",
    ),
}

ENCODERS = ("nvfp4", "int8")
LEGACY_DIRS = {"diffusion_models": "unet", "text_encoders": "clip"}
FAST_DECODER_STATUS = "Found, SHA-256 checked at render time"
FAST_NAMES = (
    ASSETS["fast_vae"].name,
    "sol_h3_vae.safetensors",
    "minimax_h3_sol_vae_int8_convrot.safetensors",
)


def model_keys(variant, encoder, fast=False, *, upscale=True, sharp=1.0):
    if variant not in ("standard", "ic", "both") or encoder not in ENCODERS:
        raise ValueError("Choose standard, ic or both and an NVFP4 or INT8 text encoder.")
    keys = [encoder, "video_vae"]
    if variant in ("standard", "both"):
        keys.extend(["fl2va", *required(False, upscale)])
    if variant in ("ic", "both"):
        keys.extend(["ref2va", *required(True, upscale, sharp)])
    if fast:
        keys.append("fast_vae")
    return list(dict.fromkeys(keys))


def required(ic, upscale=True, sharp=1.0):
    keys = ["ic", "hyperflow"] if ic else ["standard", "curve"]
    if not ic or sharp:
        keys.append("sharp")
    if upscale:
        keys.append("upscaler")
    return [*keys, "silence"]


def read_curve():
    # Only request the reference table, never the 21 GB checkpoint.
    def read(start, count):
        req = Request(
            "https://huggingface.co/" + REF,
            headers={"Range": f"bytes={start}-{start + count - 1}", "Accept-Encoding": "identity"},
        )
        with urlopen(req, timeout=TIMEOUT) as response:
            if response.status != 206:
                raise RuntimeError("Hugging Face did not accept a byte range for the LMS Sharp table.")
            data = response.read(count)
            if len(data) != count:
                raise IncompleteDownload("Incomplete LMS Sharp table download. Retry to resume.")
            return data

    length = int.from_bytes(read(0, 8), "little")
    if not 0 < length < 16_000_000:
        raise ValueError("Invalid H3 checkpoint header size.")
    entry = json.loads(read(8, length))["adaln_t_table"]
    return read(8 + length + entry["data_offsets"][0], ASSETS["curve"].size)


def _hash_file(path, digest, progress, total):
    if progress is None and hasattr(hashlib, "file_digest"):
        with path.open("rb") as f:
            hashlib.file_digest(f, lambda: digest)
        return
    buf = bytearray(16 << 20)
    view = memoryview(buf)
    done = 0
    with path.open("rb") as f:
        while n := f.readinto(buf):
            digest.update(view[:n])
            done += n
            if progress:
                progress(done, total)


def remaining(key, path):
    part = path.with_suffix(path.suffix + ".part")
    size = ASSETS[key].size
    offset = part.stat().st_size if part.is_file() and key != "curve" else 0
    return size - offset if offset <= size else size


def disk_space(directory):
    # A configured model directory may not have been created yet.
    directory = Path(directory).resolve()
    while not directory.exists() and directory != directory.parent:
        directory = directory.parent
    return directory.stat().st_dev, shutil.disk_usage(directory).free


def format_size(size):
    for unit, scale, digits in (("GB", 1e9, 2), ("MB", 1e6, 1)):
        if size >= scale:
            return f"{size / scale:.{digits}f} {unit}"
    return f"{size / 1e3:.1f} KB"


def space_errors(missing, reserve=None):
    volumes = {}
    if reserve:
        directory, size = reserve
        device, free = disk_space(directory)
        volumes[device] = (size, free, directory)
    for key, path in missing.items():
        device, free = disk_space(path.parent)
        needed = volumes.get(device, (0,))[0] + remaining(key, path)
        volumes[device] = (needed, free, path.parent)
    return [
        f"Need {needed / 1e9:.2f} GB on the drive containing {directory}, only {free / 1e9:.2f} GB free."
        for needed, free, directory in volumes.values()
        if needed > free
    ]


class PartialHash:
    """SHA-256 of the first size bytes of a download, kept so that a retry doesn't read them all again."""

    def __init__(self):
        self.size = 0
        self.digest = hashlib.sha256()


def download(key, path, progress=None, partial=None):
    asset = ASSETS[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    logging.info("Downloading %s (%s)", asset.name, format_size(asset.size))
    if part.is_file() and part.stat().st_size == asset.size:
        _hash_file(part, digest, progress, asset.size)
    elif key == "curve":
        data = read_curve()
        digest.update(data)
        part.write_bytes(data)
    else:
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if 0 < offset < asset.size else {}
        partial = partial or PartialHash()
        if headers and partial.size != offset:
            # Before connecting. This can take minutes on a slow disk, and servers drop an unread response.
            partial.digest = hashlib.sha256()
            _hash_file(part, partial.digest, progress, asset.size)
            partial.size = offset
        with urlopen(Request(asset.url, headers=headers), timeout=TIMEOUT) as response:
            resume = response.status == 206 and offset > 0
            if resume:
                if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError(f"Cannot resume {asset.name} at byte {offset}.")
            else:
                partial.size, partial.digest = 0, hashlib.sha256()
            digest = partial.digest
            with part.open("ab" if resume else "wb") as out:
                while chunk := response.read(1 << 20):
                    digest.update(chunk)
                    out.write(chunk)
                    partial.size = out.tell()
                    if out.tell() > asset.size:
                        break
                    if progress:
                        progress(out.tell(), asset.size)
    size = part.stat().st_size
    if size > asset.size:
        part.unlink()
        raise ValueError(f"{asset.name} is larger than expected. Retry the download.")
    if size != asset.size:
        raise IncompleteDownload(f"Incomplete download of {asset.name}. Retry to resume.")
    if digest.hexdigest() != asset.sha256:
        part.unlink()
        raise ValueError(f"SHA-256 mismatch for {asset.name}. Retry the download.")
    part.replace(path)


def _local_files(root):
    """Follow shared model directories, visiting each directory only once per root."""
    seen = set()
    for directory, children, files in os.walk(root, followlinks=True):
        real = os.path.normcase(os.path.realpath(directory))
        if real in seen:
            children.clear()
            continue
        seen.add(real)
        children[:] = sorted(child for child in children if child != ".git")
        relative = Path(directory).relative_to(root)
        for name in files:
            yield relative / name


def model_filenames(category):
    """Use ComfyUI's cache unless a loop or long path prevents it from building the list."""
    import folder_paths

    try:
        return folder_paths.get_filename_list(category)
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENAMETOOLONG) and getattr(exc, "winerror", None) not in (
            1921,
            206,
        ):
            raise
    roots, extensions = folder_paths.folder_names_and_paths[category]
    files = {str(name) for root in roots for name in _local_files(Path(root))}
    return folder_paths.filter_files_extensions(files, extensions)


def _download_root(category, dirs):
    # ComfyUI lists models/unet before models/diffusion_models. Keep the
    # configured priority of custom roots, but prefer the modern sibling.
    first = dirs[0]
    if first.name.lower() == LEGACY_DIRS.get(category):
        modern = first.with_name(category)
        if modern in dirs:
            return modern
    return first


def locate(keys, roots, filenames=None):
    """Share search order between the setup report and actual weight resolution."""
    found = {}
    missing = {}
    listings = {}
    for key in keys:
        asset = ASSETS[key]
        dirs = roots[asset.category]
        names = [asset.name]
        if key == "fast_vae":
            names.extend(FAST_NAMES[1:])
        if key == "ic":
            names.append("open_h3_regenerate_2k_ic_lora.safetensors")
        if key == "standard":
            names.append("open_h3_regenerate_2k_lora_fp32.safetensors")
        if key == "sharp" and "ic" not in keys:
            names.append("sharp_curve_branches.safetensors")
        for root in dirs:
            for directory in [root / "open_h3", root] if asset.category == "loras" else [root]:
                match = next((directory / n for n in names if (directory / n).is_file()), None)
                if match:
                    found[key] = match
                    break
            if key in found:
                break
        # Prefer the usual locations. Index each remaining category once, even
        # when running the standalone installer without ComfyUI's filename cache.
        if key not in found:
            if asset.category not in listings:
                paths = (
                    map(Path, filenames(asset.category))
                    if filenames is not None
                    else (p for d in dirs for p in _local_files(d))
                )
                # A link back to an ancestor can repeat the same relative path
                # many times in ComfyUI's listing. Use the shortest route.
                listings[asset.category] = sorted(paths, key=lambda p: (len(p.parts), p))
            for filename in listings[asset.category]:
                if filename.name.lower() in names:
                    match = next((d / filename for d in dirs if (d / filename).is_file()), None)
                    if match:
                        found[key] = match
                        break
        if key not in found:
            root = _download_root(asset.category, dirs)
            missing[key] = root / ("open_h3" if asset.category == "loras" else "") / asset.name
    return found, missing


def check_space(missing, reserve=None):
    errors = space_errors(missing, reserve)
    if errors:
        raise OSError("\n".join(errors))


def _connection_lost(exc):
    """True for faults that can clear on their own, unlike disk, permission and checksum errors."""
    if isinstance(exc, HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    if isinstance(getattr(exc, "reason", exc), ssl.SSLCertVerificationError):
        return False
    return isinstance(
        exc, (URLError, HTTPException, ConnectionError, TimeoutError, ssl.SSLError, IncompleteDownload)
    )


def _download_with_retries(key, path, label, progress=None, notify=None):
    size = ASSETS[key].size
    partial = PartialHash()
    attempt = 0
    while True:
        if notify:
            notify(label)  # Replaces the retry message once the download resumes.
        left = remaining(key, path)
        try:
            return download(key, path, progress, partial)
        except (OSError, HTTPException) as exc:
            if remaining(key, path) < left:
                attempt = 0
            if not _connection_lost(exc) or attempt == len(RETRY_DELAYS):
                raise
            delay = RETRY_DELAYS[attempt]
            attempt += 1
            logging.warning("Open H3 download interrupted: %s", exc)
            (notify or logging.info)(
                f"Connection lost. Retry {attempt}/{len(RETRY_DELAYS)} in {delay} s   {path.name}"
            )
        deadline = time.monotonic() + delay
        while (wait := deadline - time.monotonic()) > 0:
            if progress:
                progress(size - remaining(key, path), size)  # Also notices a cancel.
            time.sleep(min(0.5, wait))


def _shared_progress(progress, sizes):
    """Yield a callback per file that reports its bytes as part of the whole set."""
    total = sum(sizes)
    done = 0
    for size in sizes:
        yield progress and (lambda n, _, start=done: progress(start + n, total))
        done += size


def install(missing, progress=None, notify=None, *, reserve=None):
    check_space(missing, reserve)
    sizes = [ASSETS[key].size for key in missing]
    reports = _shared_progress(progress, sizes)
    for i, ((key, path), size, report) in enumerate(zip(missing.items(), sizes, reports, strict=True), 1):
        label = f"Downloading {i}/{len(missing)}   {path.name}   {format_size(size)}"
        _download_with_retries(key, path, label, report, notify)


def file_status(key, path, *, verify=False, notify=None, progress=None):
    asset = ASSETS[key]
    size = path.stat().st_size
    # NVIDIA's FP32 adapter can have the same filename as the BF16 repack.
    alternate = path.name.lower() != asset.name or (key == "standard" and size > asset.size)
    if not alternate and size != asset.size:
        raise ValueError(f"Unexpected size for {path}. Check the file or move it aside and retry.")
    if alternate or key == "fast_vae":
        # Alternate weights have no pinned size or hash. Check their declared
        # data length without importing torch or safetensors into the CLI.
        try:
            with path.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                if not 0 < length <= min(size - 8, 16_000_000):
                    raise ValueError
                header = json.loads(f.read(length))
            end = max(t["data_offsets"][1] for k, t in header.items() if k != "__metadata__")
            if 8 + length + end != size:
                raise ValueError
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            kind = "fast decoder" if key == "fast_vae" else "alternate file"
            raise ValueError(
                f"Invalid or incomplete {kind} {path}. Check the file or move it aside."
            ) from exc
        if key == "fast_vae":
            # ComfyUI accepts the standalone decoder and an encoder/decoder bundle.
            prefix = "" if "blocks.0.scale1" in header else "decoder."
            layers = {f"{prefix}blocks.{i}.scale1" for i in range(24)}
            if not layers.issubset(header) or f"{prefix}x_embedder.weight" not in header:
                raise ValueError(f"Expected a 24-layer Sol-H3 fast decoder in {path}.")
    if alternate:
        return "Alternate file, unverified"
    if not verify:
        return "Found"
    if notify:
        notify(f"Verifying {path.name}")
    digest = hashlib.sha256()
    _hash_file(path, digest, progress, size)
    if digest.hexdigest() != asset.sha256:
        raise ChecksumMismatch(f"SHA-256 mismatch for {path}. Move it aside and retry.")
    return "Verified"


def plan_install(keys, roots, allow_download=False, *, filenames=None):
    """Validate local files and return pending downloads without starting any transfers."""
    found, missing = locate(keys, roots, filenames)
    for key, path in found.items():
        file_status(key, path)
    if missing and not allow_download:
        size = sum(ASSETS[key].size for key in missing)
        raise FileNotFoundError(
            f"Open H3 needs these files (~{format_size(size)}). Run Download Open H3 Models for a full install, "
            "or enable download_missing to fetch only these:\n" + "\n".join(map(str, missing.values()))
        )
    return found, missing


def resolve(keys, roots, allow_download=False, progress=None, notify=None, *, filenames=None):
    found, missing = plan_install(keys, roots, allow_download, filenames=filenames)
    install(missing, progress, notify)
    return {**found, **missing}


def setup(keys, roots, action="check", **kwargs):
    """Inspect the selected set without loading tensors or opening a network connection by default."""
    report, _ = _setup(keys, roots, action, **kwargs)
    return report


def _setup(keys, roots, action, *, filenames=None, notify=None, progress=None, compact=False, reserve=None):
    if action not in ("check", "download missing", "verify"):
        raise ValueError("Choose check, download missing or verify.")
    found, missing = locate(keys, roots, filenames)
    lines = []
    problems = []
    reports = _shared_progress(progress, [path.stat().st_size for path in found.values()])
    for (key, path), report in zip(found.items(), reports, strict=True):
        try:
            label = file_status(key, path, verify=action == "verify", notify=notify, progress=report)
        except ValueError as exc:
            problems.append(str(exc))
            continue
        if compact and key == "fast_vae" and label == "Found":
            lines.append(f"Fast decoder   {FAST_DECODER_STATUS}   {path}")
        elif not compact or label != "Found":
            lines.append(f"{label}   {path}")
    if action == "download missing" and missing and not problems:
        install(missing, progress, notify, reserve=reserve)
        lines.extend(f"Downloaded and verified   {path}" for path in missing.values())
        lines.append("Refresh node definitions to see newly installed files.")
        missing = {}
    if missing:
        problems.extend(space_errors(missing, reserve))
    if missing:
        total = sum(remaining(key, path) for key, path in missing.items())
        lines.extend(f"Missing   {path}" for path in missing.values())
        noun = "file" if len(missing) == 1 else "files"
        lines.insert(0, f"{len(missing)} {noun} missing. Remaining download at least {format_size(total)}.")
    elif not problems:
        lines.insert(0, "All required files found.")
    if problems:
        lines = ["Check failed", *problems, *lines]
    return "\n".join(lines), not (missing or problems)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Install Open H3 weights.")
    parser.add_argument("variant", choices=["standard", "ic", "both", "fast_vae"])
    parser.add_argument("--models", required=True, type=Path, help="ComfyUI models directory")
    parser.add_argument(
        "--include-base", action="store_true", help="Also install the base, text encoder and VAE."
    )
    parser.add_argument("--encoder", choices=ENCODERS, default="nvfp4")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Check names, sizes and free space without downloading."
    )
    mode.add_argument("--verify", action="store_true", help="Also check SHA-256 hashes without downloading.")
    args = parser.parse_args(argv)
    keys = [args.variant] if args.variant == "fast_vae" else []
    for ic in [False, True]:
        if args.variant in ("both", "ic" if ic else "standard"):
            keys.extend(required(ic))
    if args.include_base:
        if args.variant not in ("standard", "ic", "both"):
            parser.error("--include-base requires standard, ic or both")
        keys = model_keys(args.variant, args.encoder)
    roots = {ASSETS[k].category: [args.models / ASSETS[k].category] for k in keys}
    for category, legacy in LEGACY_DIRS.items():
        if category in roots:
            # Match ComfyUI's search order, even when both copies exist.
            roots[category].insert(0 if category == "diffusion_models" else 1, args.models / legacy)
    keys = list(dict.fromkeys(keys))
    action = "verify" if args.verify else "check" if args.check else "download missing"
    try:
        report, ready = _setup(keys, roots, action)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(report)
    return 0 if ready else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
