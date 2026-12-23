# <img src="images/icon-small.svg" width="26" height="26" alt=""> Open H3 setup and reference

[First run](../README.md#first-run) | [Model downloads](../README.md#model-downloads) | [Benchmarks](../BENCHMARKS.md)

## Base files

Install **three files** under `ComfyUI/models/`. If you already use [Comfy-Org's MiniMax H3 models](https://huggingface.co/Comfy-Org/MiniMax-H3), you can reuse matching files in your configured model folders.

| Folder | Download one file per row |
| --- | --- |
| `diffusion_models/` | [Ref2VA for IC](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors) or [FL2VA for standard](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors). Both are pruned INT8 models (21 GB each). |
| `text_encoders/` | [Qwen3-VL 32B H3 NVFP4](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors) (15.7 GB) or [INT8](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors) (27.1 GB) |
| `vae/` | [MiniMax H3 video VAE FP16](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors) (5.2 GB). You can skip the audio VAE. |

NVFP4 works without a Blackwell GPU. When you open a fresh example, the loader, setup and Preflight select INT8 if it's the only installed H3 32B encoder. They prefer NVFP4 when both are available. Workflows you save keep your selection.

ComfyUI offers downloads for the missing files used by the example's loaders. The encoder is selected when the workflow opens, so its download may appear on the canvas after the template preview. If your browser saves a file to Downloads, move it into the folder above. Refresh node definitions or restart ComfyUI, then run [model setup](../README.md#model-downloads) for the remaining files.

## Adapters and offline setup

To prepare a complete installation on a connected computer, open a terminal in this node pack's directory. Replace the path with your ComfyUI models directory or a staging folder.

The installer checks subfolders, including linked directories. It also recognizes bases in `unet/` and text encoders in `clip/`. On a default installation, new downloads go to `diffusion_models/` and `text_encoders/`. If you configured extra model paths in ComfyUI, use the download workflow to search them.

```sh
python open_h3/weights.py standard --include-base --models "/path/to/ComfyUI/models" --check
python open_h3/weights.py standard --include-base --models "/path/to/ComfyUI/models"
python open_h3/weights.py standard --include-base --models "/path/to/ComfyUI/models" --verify
```

- `--check` checks filenames, sizes and disk space offline. Exit code `1` means files are missing, invalid or there isn't enough disk space.
- Omit `--check` to download missing files. The installer retries dropped connections for a few minutes, resumes partial transfers when the server supports it and checks each new download's size and SHA-256. If an existing file has the wrong size, move it aside and retry.
- `--verify` checks the SHA-256 of installed files offline. Alternate weights without a pinned hash are marked unverified. You can also choose **verify** in the [download workflow](../example_workflows/Download%20Open%20H3%20Models.json).

Use `ic` for Ref2VA or `both` for both refiners. Add `--encoder int8` to use the larger text encoder. Omit `--include-base` if you installed the three base files manually. For the optional decoder, run `python open_h3/weights.py fast_vae --models "/path/to/ComfyUI/models"`.

Copy the resulting subfolders into the offline computer's `ComfyUI/models/` directory and restart ComfyUI. Leave **download_missing** off.

### Adapter filenames and alternative weights

| File in `models/loras/open_h3/` | Used by |
| --- | --- |
| `open_h3_regenerate_2k_lora.safetensors` | Standard refiner, Turbo and Sharp |
| `adaln_t_table.bin` | Standard, Ref2VA time curve for Sharp |
| `open_h3_regenerate_2k_ic_lora_bf16.safetensors` | IC refiner |
| `minimax_h3_hyperflow_8step_lora_bf16.safetensors` | IC, including time corrections for the pruned base |
| `minimax_h3_lms_v1.0_r64.safetensors` | Standard uses the curve branches. IC uses the full adapter when `sharp` is enabled. |
| `silence_audio_124f.safetensors` | Both refiners |

The downloader puts [`minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors`](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC/tree/main/latent_upsampler) in `models/latent_upscale_models/`. IC `hf8` skips upscaling.

The default refiners use [DeepBeepMeep's BF16 repacks](https://huggingface.co/DeepBeepMeep/MiniMax-H3/tree/main/loras). NVIDIA's FP32 weights also work under the original standard filename or `open_h3_regenerate_2k_ic_lora.safetensors` for IC. Standard also accepts `sharp_curve_branches.safetensors` in place of the LMS file. IC requires the [HyperFlow repack](https://huggingface.co/DeepBeepMeep/MiniMax-H3/blob/main/loras/HyperFlow-H3-8step-LoRA-NOTICE) for the pruned Ref2VA base.

## Keep the whole frame

Set **framing** to `preserve` to fit the whole picture inside the selected resolution without adding bars. For example, a square video at 1080p comes out at 1080 × 1080. Choose `center crop` to fill a fixed landscape or portrait frame and trim the edges.

| Input | 768p | 1080p | 2K | 4K |
| --- | --- | --- | --- | --- |
| 16:9 | 1344 × 756 | 1920 × 1080 | 2560 × 1440 | 3840 × 2160 |
| 4:3 | 1024 × 768 | 1440 × 1080 | 1920 × 1440 | 2880 × 2160 |
| Square | 768 × 768 | 1080 × 1080 | 1440 × 1440 | 2160 × 2160 |
| 3:5 portrait | 768 × 1280 | 1080 × 1800 | 1440 × 2400 | 2160 × 3600 |
| 21:9 | 1344 × 576 | 1920 × 822 | 2560 × 1098 | 3840 × 1646 |

**Draft size** controls the resolution used to encode your source. With `auto`, a 768p render starts from a 576p canvas for FL2VA or 384p for IC. Higher output resolutions use a 768p canvas. For example, even a 3840 × 2160 input goes through a 1344 × 768 draft canvas when rendering at 4K. Expect changes to existing detail. IC requires the 768p draft setting for outputs above 768p.

## Longer videos

Leave **Advanced → long_video** on `auto` for most clips. Keep the entire video connected to **draft**. The refiner joins the passes and keeps one continuous soundtrack. Each pass starts with the finished end of the one before it, so new detail carries on across the join.

| Mode | Behavior |
| --- | --- |
| `auto` | Tries one pass for up to 15 seconds if memory allows. Uses windows for longer clips or when the full clip won't fit. |
| `windows` | Processes overlapping 124-frame sections. A 10-second clip takes two passes and a 15-second clip takes three. |
| `single pass` | Forces one attempt, up to 15 seconds. Passes longer than 124 frames are experimental. |

For a 10-second 16:9 clip processed in windows, allow about 6 GB of temporary space at 1080p or 10.6 GB at 2K.

### Preflight

In [Open H3 Preflight](../example_workflows/Open%20H3%20Preflight.json), select your clip and match the settings to your render. Queue it to see output dimensions, frame count and estimated passes. Scanning a long clip can take a while. Preflight never loads or downloads models.

- Preflight counts **displayed frames**, excluding hidden frames at the start of an MP4. It accounts for rotation, trims and crops and tests **RGB conversion** on a small sample of each YUV color profile.
- It checks for **audio** samples it can decode within the selected range. A trim that starts after the soundtrack ends reports `audio none`.
- For **joined clips**, display dimensions must match. Preflight uses the first clip's frame rate for all segments before calculating the 24 fps output. If only some segments have audio, supply a complete soundtrack or remove the audio.
- For video, the report shows how much **system RAM** the decoded source needs, how much is free and whether the refiner will try to read the clip in parts.
- To estimate **disk space**, Preflight checks the example model filenames and adds up remaining downloads and temporary frame storage on each drive. Allow extra space for saved checkpoints and the exported video.

## More workflows

### Optional video captioning

[Local Prompt](../example_workflows/Open%20H3%20Regenerate%202K%20Local%20Prompt.json) needs a **second text model**. Use ComfyUI's download prompt or put [`qwen3vl_4b_bf16.safetensors`](https://huggingface.co/Comfy-Org/Qwen3-VL/resolve/main/text_encoders/qwen3vl_4b_bf16.safetensors) (8.9 GB) in `models/text_encoders/`. The pack's setup workflow skips this optional caption model. Keep the 32B H3 encoder selected in **Load Open H3 Models**.

**Open H3 Video to Prompt** finds the example's 4B model in subfolders. If you use a 2B or 8B Qwen3-VL model, select it in **caption_model**. The node describes six frames locally and sends the result to FL2VA. To make corrections, copy the text from **Preview as Text**, disconnect the prompt wire and paste your edit into the refiner.

### Optional fast decoder

Use [Advanced](../example_workflows/Open%20H3%20Regenerate%202K%20Advanced.json) to sample once and try different decoders, or open **Advanced → decoder** on either refiner. Keep the full video VAE connected. The [fast decoder](../BENCHMARKS.md#choosing-a-decoder) uses more VRAM and can change fine details.

Use `standard` to decode with the connected VAE. Both `auto` and `fast` support StreamRender and compatible 24-layer Sol-H3-VAE files.

| Situation | `auto` | `fast` |
| --- | --- | --- |
| No fast decoder installed | Uses the connected VAE. Never downloads a decoder. | Downloads StreamRender (6.47 GB) if `download_missing` is on. Otherwise stops with an error. |
| Too little memory, including during decoding | Uses the connected VAE. | Uses the connected VAE. |
| File fails validation, or loading or decoding fails for another reason | Uses the connected VAE. | Stops with an error. |

The combined refiners check device capacity before sampling and available memory at decode time. If the decoder switches to the connected VAE, the node and ComfyUI console show why.

Before downloading, the combined refiners check that each drive has room for missing files and temporary frames. They verify StreamRender's SHA-256 before sampling and cache the result, including mismatches, until the file changes or ComfyUI restarts.

To recheck StreamRender, open [Download Open H3 Models](../example_workflows/Download%20Open%20H3%20Models.json), turn on **fast_decoder**, set **action** to `verify` and queue the workflow. Verification skips the decoder by default. For Sol-H3-VAE, the installer checks the file structure and reports `Alternate file, unverified` because it has no reference hash.

Without dynamic VRAM, keeping the fast decoder loaded during sampling can take about 6.5 GB of extra system RAM. Choose `standard` if you're low on RAM.

To install manually, put [StreamRender](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K/blob/main/vae_fast/fast_h3_vae_noncausal_24l.safetensors) or [Sol-H3-VAE](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) in `models/vae/`. You only need one.

### Experimental motion guidance

If the refiner changes the timing of a gesture or expression, compare [Motion Guidance IC](../example_workflows/Open%20H3%20Motion%20Guidance%20IC.json) at `0` (off) and `0.7` with the same seed. Both refiners expose **motion guidance** under **Advanced**. It follows the timing of the original footage.

Reduce guidance if you see trails or softer detail. Upscaling with guidance adds a VAE encode and can use 5.5 GB of temporary space for 124 frames at 2K.

### MiniMax H3 Pro

[IC with H3 Pro](../example_workflows/Open%20H3%20Regenerate%202K%20IC%20with%20H3%20Pro.json) starts at 2K and requires [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro). Its **Fast Sampling** node sits between the model loader and the refiner. The `auto` setting uses sparse attention to lower peak memory use and can change fine details.

## Recover a video

By default, the refiner saves a checkpoint **after sampling finishes and before decoding starts**. If decoding fails or you cancel it, you can recover the video without sampling again. Recovery can't resume interrupted sampling.

1. Open [Recover Video](../example_workflows/Open%20H3%20Recover%20Video.json). **Load Open H3 Checkpoint** uses the newest file in `output/open_h3_latents/`.
2. To recover an older render, refresh node definitions and select its file. Filenames include the date, output size and length.
3. Choose your full H3 video VAE and queue with **decoder** set to `standard`.

**Advanced → checkpoint** defaults to `on failure`. It deletes the file as soon as decoding succeeds, before **Save Video** runs. Choose `keep` before sampling to protect against export failures, or `off` to skip the checkpoint. Files include the original soundtrack when present.

## Technical reference

### Custom workflows, latents and checkpoints

The standard ComfyUI loaders work too. Choose `minimax` in **Load CLIP**. Connect `MODEL`, `CLIP` and the full video `VAE` to the refiner.

**Open H3 Refine Latent** separates sampling from **Open H3 Decode**. Enable `save_checkpoint` to keep a copy. A five-second 2K FP32 latent takes about 51 MB before audio.

- IC needs video or RGB frames and a VAE. FL2VA also accepts one native H3 video or joint audio/video latent with up to 107 temporal samples. This bypasses pixel encoding and `draft_size`. Use `preserve` for custom sizes and connect decoded audio to `audio` to retain a joint latent's soundtrack.
- The combined refiners return `video` with audio, `frames` as a joined RGB batch and `latent` with one padded sample per pass. **Open H3 Decode** uses `open_h3_window_starts` and `open_h3_frame_count` to join passes. It also restores the saved dimensions.

### How the nodes work

Both refiners use ComfyUI's Euler sampler with CFG 1. They sample with encoded silence, then attach the source soundtrack trimmed to the rendered duration. ComfyUI manages model offloading and VAE tiling.

The refiners check the prompt, settings, clip length and installed adapters **before ComfyUI loads the models**, so most mistakes stop a render within seconds. The base model, text encoder and VAE can only be checked once they load.

**Standard** ([code](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K), [model](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K)) encodes the draft and enlarges its latent with a learned 3D upscaler. The three-step schedule runs from 0.909375 through 6/7 and 2/3 to zero. The two-step preset starts at 0.7. A custom `start_sigma` rebuilds the intervals using H3's shift of 6.

**IC** ([code](https://github.com/NVlabs/Sana/tree/sol-engine/models/Open-H3-Regenerate-2K/IC), [model](https://huggingface.co/Efficient-Large-Model/Open-H3-Regenerate-2K-IC)) sends draft frames to Qwen3-VL and keeps the nearly clean draft latent in the Ref2VA sequence. The HyperFlow schedules start at about 0.835 for `up3` and 0.923 for `up4`. The `sharp` control adjusts LMS independently.

**Motion guidance** compares frame-to-frame changes across the whole scene during denoising. When upscaling video, it encodes the draft again at the target size. With a native H3 latent it uses the enlarged latent directly. Changing guidance requires another sampling run.

**Timing and framing** depend on the input. The refiner converts video to 24 fps using the reported average frame rate and treats image batches as 24 fps. H3 pads each pass to `17k + 5` frames and works on a 32-pixel grid. The decoder removes padding, blends up to 12 frames per overlap and restores even output dimensions. Passes start a multiple of 17 frames apart, the length of a block in H3's VAE, so neighbors share 2 to 32 latent frames. The second one samples with those marked as finished. The 4K upscaler runs through a 2K intermediate.

**Memory use** grows with the number of frames in a pass. In `auto` mode, if sampling runs out of GPU memory on a pass longer than 124 frames, the refiner retries in windows. A decoded source takes 12 bytes per pixel, so a minute of 1080p at 30 fps would need 45 GB of system RAM. Once an MP4, MOV, MKV or WebM file would take more than half of the free RAM, the refiner reads it in parts of up to 4 GB instead. It first checks where the file can be split cleanly, which adds a few passes of decoding. Files with no clean place to split, other formats, clips joined with **Concatenate Video** and frame batches still have to fit. The refiner releases the source before sampling. It only keeps a fully read clip while an `auto` single pass might need to retry in windows. Multi-pass RGB outputs of 4 GiB or more use a memory-mapped file in ComfyUI's temporary directory until the cache releases them. The combined refiners claim that space before sampling, so a full disk stops the render early.

## Development

Run `python -m unittest discover -s tests -v` with PyTorch, NumPy and safetensors installed. Install PyAV (`av`) to include the video preflight tests. Tests run on CPU without downloading models.

[CI](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/actions/workflows/ci.yml) runs the tests on Linux with Python 3.10 and 3.13 and on Windows with Python 3.13. It also checks formatting with Ruff and validates the files that ship in the registry package.

The [ComfyUI compatibility check](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/actions/workflows/comfyui-compat.yml) runs on pull requests, pushes to `main` and daily when versions change. The daily run keeps an issue open while it fails. It tests the minimum and latest ComfyUI releases with their bundled frontends, plus the newest frontend on the latest release. The daily run adds ComfyUI's `master` branch. The check covers node registration, runs model setup in `check` mode, sends the hummingbird clip through Preflight for both refiners and confirms that a bad setting stops a render before any model loads.

The browser tests open each standalone example on the classic canvas and Nodes 2.0. They check saved settings, connections, output filenames and the exact URLs behind **Download All** with an empty model directory and with a nested INT8 encoder filename. They intercept the downloads before any weights transfer. The three H3 Pro examples get schema and model link checks only.

The unit tests replace ComfyUI with stand-ins. The compatibility check also renders through ComfyUI's own H3 code, using tiny models with random weights. It runs FL2VA in windows with motion guidance and Ref2VA IC in a single pass with the fast decoder. It fails if ComfyUI stops calling something the pack patches. It can't judge image quality or GPU memory use, so try a real render before a release. To run it yourself, use ComfyUI's Python. It needs no weights or GPU:

```
python .github/comfyui-compat/render.py --comfyui path/to/ComfyUI
```

If a change affects how the Standard workflow looks, start a ComfyUI with this version of the pack and run `python .github/comfyui-compat/screenshot.py` to retake the README screenshot. It needs Playwright and Chrome. Set `COMFYUI_URL` if ComfyUI isn't on port 8188. The script doesn't need models and doesn't queue or save anything in ComfyUI.

### Releases

For a release PR, set the version in `pyproject.toml` and add a matching `## X.Y.Z` section at the top of the [changelog](../CHANGELOG.md). The first paragraph appears on the Comfy Registry. Keep it to 500 characters of plain text.

Merging a new version section into `main` runs the checks again. After they pass, CI publishes the package with the `REGISTRY_ACCESS_TOKEN` Actions secret and creates the GitHub release from the same commit. Edits to existing notes and manual compatibility runs skip publishing. If the registry upload succeeds but the GitHub release fails, rerun the original workflow. It checks for the published version before uploading.

Published releases are immutable: their tag and files can't change, and a deleted version number can't be used again. The title and notes stay editable. To add a cover image, edit the release on GitHub and drag the image into the notes, instead of attaching it as a release file.
