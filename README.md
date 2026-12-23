<h1 align="center"><img src="docs/images/banner-readme.png" alt="Open H3 Regenerate 2K — Local video refinement for ComfyUI" width="840"></h1>

<p align="center">
  <a href="#installation">Installation</a> &nbsp; | &nbsp;
  <a href="#model-downloads">Model downloads</a> &nbsp; | &nbsp;
  <a href="#first-run">First run</a> &nbsp; | &nbsp;
  <a href="#troubleshooting">Troubleshooting</a> &nbsp; | &nbsp;
  <a href="BENCHMARKS.md">Benchmarks</a>
</p>

**Upscale existing video to 768p, 1080p, 2K or 4K** with [NVIDIA's Open H3](https://nvlabs.github.io/Sana/Open-H3-Regenerate-2K/). Start with camera footage or AI-generated video. Both starter workflows run locally in ComfyUI, keep the full frame and original audio, and export at **24 fps**.

[Choose how much detail Open H3 redraws](#how-much-should-the-model-redraw). Check faces, text and small objects for changes.

<p align="center">
  <a href="docs/images/hummingbird-fl2va-detail.png"><img src="docs/images/hummingbird-fl2va.webp" width="840" alt="A hummingbird turns its head. The 576p draft is on the left. The 2K FL2VA render on the right shows finer feathers and trees reflected in the eye."></a>
</p>

The default three-step **FL2VA** preset draws finer feathers and turns the glint in the eye into a reflection of trees. Both hummingbird previews play at 12 fps and show matching crops of the 1024 × 576 AI-generated draft and the 2560 × 1440 renders.

[View FL2VA at full resolution](docs/images/hummingbird-fl2va-detail.png) | [Run the 2K demos](#hummingbird-demos) | [Try your own video](#first-run)

## Before you install

| Requirement | What to plan for |
| --- | --- |
| ComfyUI | 0.49.3 or newer with native MiniMax H3 support |
| Tested hardware | Windows 11, RTX 5080 with 16 GB VRAM and 64 GB system RAM |
| Model storage | About 50 GB for FL2VA, 51 GB for IC or 78 GB for both with the NVFP4 encoder |
| Extra space | Allow room for output and temporary files. A 10-second 2K clip in windows uses about 10.6 GB of temporary space. |

The test system gives a [measured reference](BENCHMARKS.md#peak-memory). Minimum memory requirements for other GPUs are unknown. Start at 768p.

On the RTX 5080, a 150-frame FL2VA render at 768p with two overlapping windows took **166.1 seconds** (median of three runs), down from 179.4 seconds. The five-second, single-window clip took about the same time as before. [Compare render times and output](BENCHMARKS.md#pipeline-performance).

## Which model should I use?

| Choose | Best for | Prompt | First settings |
| --- | --- | --- | --- |
| [Standard (FL2VA)](example_workflows/Open%20H3%20Regenerate%202K.json) | Adding texture, short shots or adjusting how much gets redrawn | Describe the scene | `3 steps`, try `0.8` for less change |
| [In-context (Ref2VA IC)](example_workflows/Open%20H3%20Regenerate%202K%20IC.json) | Keeping faces, gestures and camera movement close to the draft | Optional | `up3`, sharpness `1.0` |

**IC needs at least 113 frames after conversion to 24 fps** (about 4.7 seconds). Use FL2VA for shorter clips. You only need one base model to get started.

<p align="center">
  <a href="docs/images/hummingbird-detail.png"><img src="docs/images/hummingbird.webp" width="840" alt="The same 576p hummingbird draft on the left and the 2K Ref2VA IC render on the right. IC keeps the broad feather shapes above the eye."></a>
</p>

With the same prompt and seed, **Ref2VA IC** stays closer to the original feather pattern and eye reflection. For a middle ground on this clip, try FL2VA at `0.8` strength.

[View IC at full resolution](docs/images/hummingbird-detail.png) | [Compare the draft, IC and both FL2VA settings](docs/images/hummingbird-comparison.png)

<details>
<summary><strong>Which Open H3 node pack should I use?</strong></summary>

Choose this pack to refine an existing clip. [rdh9616's pack](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate) can also generate the draft. [AILab's node](https://github.com/1038lab/ComfyUI-Open-H3-Regenerate-2K) fits into an existing H3 workflow just before sampling.

| Feature | This pack | rdh9616 | AILab |
| --- | --- | --- | --- |
| Start with | Video, frames or an H3 latent | Video, prompt or reference image | Upscaled H3 audio/video latent |
| Refinement | FL2VA or Ref2VA IC | FL2VA, with optional Ref2VA draft generation | Ref2VA base with full or rank-128 adapter |
| Output | Video, frames and latent | Video or saved latent | Patched model, latent and noise schedule for your sampler |
| [Framing](docs/REFERENCE.md#keep-the-whole-frame) | Preserve aspect ratio or center crop | Center crop to a preset | Set before the node |
| [Longer videos](docs/REFERENCE.md#longer-videos) | One pass or overlapping windows | Trim to `max_frames` | Set before the node |
| [Video captioning](docs/REFERENCE.md#optional-video-captioning) | Local Qwen3-VL | OpenAI-compatible vision server | Handled separately |
| Latent upscaling | Native ComfyUI upscaler | Separate upscaler pack | Supply an upscaled latent |
| [Model setup](#model-downloads) | Built-in downloader, ComfyUI download links or manual | Manual | Automatic adapter downloads, manual base setup |
| [Motion guidance](docs/REFERENCE.md#experimental-motion-guidance) | Experimental, off by default | Not documented | Not documented |
| [Decode recovery](docs/REFERENCE.md#recover-a-video) | Reload a saved latent | Reload a saved latent | Handled after sampling |
| [Fast decoder](docs/REFERENCE.md#optional-fast-decoder) | StreamRender with VAE fallback | StreamRender with optional VAE fallback | Choose your own decoder |

Compared with the [rdh9616](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate/blob/46ff77854417ed6d6f99d10ee4430faa7e9e72bf/README.md) and [AILab](https://github.com/1038lab/ComfyUI-Open-H3-Regenerate-2K/blob/5552c70b2fe506e25b7654f73955c56722d30ede/README.md) READMEs on December 19, 2026.

</details>

## Installation

In **ComfyUI Manager**, search for **Open H3 Regenerate 2K** and click **Install** on the pack by **bardisty**.

<details>
<summary>Can't find it in Manager? Install with Git or a ZIP file</summary>

To install with Git, run this command from your ComfyUI directory.

```sh
git clone https://github.com/bardisty/comfyui-open-h3-regenerate-2k.git custom_nodes/open-h3-regenerate-2k
```

To install without Git, choose **Code → Download ZIP** on GitHub. Extract the archive into `ComfyUI/custom_nodes/` and rename the extracted folder to `open-h3-regenerate-2k`. Check that `__init__.py` sits directly inside that folder.

</details>

Restart ComfyUI and refresh your browser. Search the node library for **Open H3** or look under **video → Open H3**. Open the example workflows from **Templates** or drag the JSON files from `example_workflows/` onto the canvas.

## Model downloads

For a complete install, use **Download Open H3 Models**. If you open a render example first, ComfyUI can offer the missing base model, text encoder and video VAE. [Local Prompt](docs/REFERENCE.md#optional-video-captioning) also offers its separate caption model.

Even after **Download All**, run setup for the adapters and upscaler. It reuses files already in your [model folders](docs/REFERENCE.md#base-files).

1. Open [Download Open H3 Models](example_workflows/Download%20Open%20H3%20Models.json). Choose `FL2VA`, `Ref2VA IC` or `both`. Leave **fast_decoder** off for your first run.
2. Check **encoder**. New installations default to `nvfp4`. If you have the H3 32B INT8 encoder alone, the examples select `int8` automatically and skip the 15.7 GB NVFP4 download.
3. Queue with **action** set to `check`. **Preview as Text** lists installed files, missing files and remaining download size. It warns if a drive is short on space. Check mode works offline.
4. If anything is missing, choose `download missing` and queue again. This fetches the base model, text encoder, video VAE, adapters and upscaler from Hugging Face. Dropped connections are retried. If the download still stops, queue again to resume.
5. Refresh node definitions or restart ComfyUI. To check the SHA-256 hashes of installed files, set **action** to `verify` and queue again. Turn on **fast_decoder** to include [StreamRender](docs/REFERENCE.md#optional-fast-decoder).

The refiner's **download_missing** switch only fetches auxiliary files. Use the download workflow for base models. [Manual downloads](docs/REFERENCE.md#base-files) | [Offline installation](docs/REFERENCE.md#adapters-and-offline-setup)

## First run

1. Open [Standard](example_workflows/Open%20H3%20Regenerate%202K.json) or [IC](example_workflows/Open%20H3%20Regenerate%202K%20IC.json) to match the model you installed. Both work without MiniMax H3 Pro.
2. Choose a short clip in **Load Video**, or upload the [five-second hummingbird draft](docs/examples/hummingbird.mp4). **Load Open H3 Models** finds the example filenames in subfolders. If you have both encoders, it defaults to NVFP4. Use **text_encoder** to switch.
3. Describe the subject and movement, for example “A hummingbird slowly lifts its bill. Sunlight catches its green and orange feathers.” You can also paste the original prompt or leave it blank for IC.
4. Keep **resolution** at `768p` and **framing** at `preserve`. Queue the workflow. **Save Video** writes to `ComfyUI/output/video/` with the main settings in the filename.
5. Check the motion and fine detail. Keep the seed fixed and try `1080p` or `2K` when you're happy with the result.

<p align="center">
  <a href="docs/images/workflow.png"><img src="docs/images/workflow.png" width="840" alt="The Standard starter workflow in ComfyUI. Load Video connects to draft, Load Open H3 Models connects to model, clip and vae, and the refiner's video output connects to Save Video. The refiner shows the prompt, 768p resolution, 3 steps, regeneration strength 0 and preserve framing."></a>
</p>

**Checking a longer clip first?** Open [Open H3 Preflight](example_workflows/Open%20H3%20Preflight.json), select your video and match the intended sampler and settings. Queue it to [check the clip and estimate disk space](docs/REFERENCE.md#preflight) without loading models. The report also shows output dimensions, frame count and estimated passes. The `auto` pass count can change with available memory.

## Hummingbird demos

<p align="center">
  <a href="docs/images/hummingbird-split.png"><img src="docs/images/hummingbird-split.png" width="840" alt="One frame split through the hummingbird’s crown and throat. The 576p draft is on the left and the three-step 2K FL2VA render is on the right."></a>
</p>

These workflows use [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) for Fast Sampling. Install it and [download the matching model](#model-downloads). Each workflow loads the bundled clip and prompt directly. The measured runs below used the NVFP4 encoder.

| Workflow | Settings | Observed render time |
| --- | --- | --- |
| [FL2VA demo](example_workflows/Open%20H3%20Hummingbird%20Demo%20FL2VA.json) | Three steps, strength `0` (preset) | 5 min 5 s |
| Same workflow with less change | Set regeneration strength to `0.8` | 5 min 21 s |
| [IC demo](example_workflows/Open%20H3%20Hummingbird%20Demo%20IC.json) | `up4`, sharpness `1.65` | 12 min 43 s |

Each time covers one 5-second, 2560 × 1440 render on the RTX 5080 above. ComfyUI reused some cached inputs or models. All three runs used seed `42`, Fast Sampling `auto`, `preserve` framing and the standard decoder. [Compare the same frame](docs/images/hummingbird-comparison.png) | [More benchmarks](BENCHMARKS.md)

<details>
<summary>Prompt used for all three renders</summary>

> An extreme close-up wildlife shot of a single hummingbird in left profile against softly defocused green forest foliage and golden bokeh. The perched bird raises its closed black bill, tilts its head slightly toward the viewer and settles back. A sharp catchlight reflects the trees in its glossy black eye. Individual emerald and turquoise crown feathers and the fine barbs of the red and copper-gold throat feathers glint as the bird turns. Warm sunlight outlines the crown. Locked camera, shallow depth of field and natural motion blur.

</details>

## How much should the model redraw?

For FL2VA, set **regeneration strength** (`start_sigma`). **Zero selects the sampler preset.** With three steps, the preset allows more change than `0.8`. Keep the seed fixed when comparing settings.

| Strength | What to expect with three steps |
| --- | --- |
| `0` (default) | NVIDIA's schedule, starting at 0.909375. In the [convertible test](BENCHMARKS.md), houses replaced the overpass. |
| `0.7` | Closest match to the original overpass and bumper in that test. |
| `0.8` | The overpass stayed, but the badge and plate changed. |
| `1.0` | Start from pure noise. |

<p align="center">
  <img src="docs/images/convertible.webp" width="840" alt="The same red convertible before and after refinement. Open H3 sharpens the grille and changes the hood badge.">
</p>

At `0.8`, the grille gets sharper and the hood badge changes shape. This 12 fps preview compares the 1024 × 768 draft with the [1440 × 1080 benchmark render](BENCHMARKS.md#choosing-a-decoder) using FL2VA, H3 Pro and the standard decoder.

For IC, start with `up3`. Try `up4` for more change or `hf8` for eight steps starting from noise. Leave `start_sigma` at `0` if you're using the Advanced workflow with IC.

## More workflows

- [Generate a prompt locally](docs/REFERENCE.md#optional-video-captioning) with a separate caption model.
- [Try a faster decoder](docs/REFERENCE.md#optional-fast-decoder) or [compare decoders](example_workflows/Open%20H3%20Regenerate%202K%20Advanced.json) using a saved latent.
- [Guide motion](docs/REFERENCE.md#experimental-motion-guidance) if gestures or speech drift.
- [Use IC with H3 Pro](docs/REFERENCE.md#minimax-h3-pro) on your own footage.

## Troubleshooting

| Problem | Try this |
| --- | --- |
| Missing model or interrupted download | Run [model setup](#model-downloads) again and refresh node definitions. Select the installed filenames in the loader. |
| SHA-256 mismatch | If `verify` flags an installed file, move it outside your model folders. Run [model setup](#model-downloads) with `download missing` to retry. |
| Missing Fast Sampling node | Install MiniMax H3 Pro for the demos or use a [starter workflow](#first-run). |
| Wrong base or H3 time curve | Select the pruned Ref2VA base for IC or pruned FL2VA for standard. |
| Cannot convert a frame to RGB or read the audio | Re-encode the source from the original footage, then run [Preflight](docs/REFERENCE.md#preflight) on the new file. |
| Edges are missing | Set framing to `preserve` and refine again. [Check output dimensions](docs/REFERENCE.md#keep-the-whole-frame). |
| GPU memory runs out | Try `768p`, `draft_size = auto` and the standard decoder. For long clips, try `long_video = windows`. |
| Fast decoder switches to the connected VAE | Check the node message or ComfyUI console. If VRAM is low, reduce the resolution. If the decoder file is missing or invalid, [check the installation](docs/REFERENCE.md#optional-fast-decoder). |
| Progress pauses during decoding | Decoding can take minutes after sampling finishes. The fast decoder only moves the bar after each pass. Check the stage text and ComfyUI console. |
| Not enough temporary space | Free some space, shorten the clip or lower the resolution. To use another drive, start ComfyUI with `--temp-directory` and a folder on that drive. |
| Decoding failed or was canceled | [Recover the video](docs/REFERENCE.md#recover-a-video) from the checkpoint named in the error or console. Use `checkpoint = keep` to protect against export failures too. |

Still stuck? [Report a bug](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/issues/new?template=bug_report.yml). Only a short description is required.

## FAQ

**Can I keep 30 or 60 fps?** Output is fixed at 24 fps. The refiner skips or repeats source frames and trims audio to the rendered duration. For variable-frame-rate footage, convert to a constant frame rate first. Image batches count as 24 fps.

**Can I refine a video at its original resolution?** Yes, if the output size matches. Even a 4K source passes through a smaller [draft canvas](docs/REFERENCE.md#keep-the-whole-frame), so fine details can change.

**Why is a one-second test slow?** The refiner pads short clips to 124 frames internally and removes the padding before export.

**Can I render a full minute?** Yes. Leave [long_video](docs/REFERENCE.md#longer-videos) on `auto` and split shots at cuts if needed. At 2K, a minute of 16:9 video needs about 64 GB of temporary disk space for the joined frames alone. If the decoded source would take more than half of your free system RAM, the refiner tries to read MP4, MOV, MKV and WebM files in parts.

[Technical reference](docs/REFERENCE.md#technical-reference) | [Development and tests](docs/REFERENCE.md#development)

## Credits

- [NVlabs/Sana](https://github.com/NVlabs/Sana) released the Open H3 refiners for [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3). [Comfy-Org](https://huggingface.co/Comfy-Org/MiniMax-H3) provides the ComfyUI weights.
- The refiners use [HyperFlow](https://huggingface.co/VideoRebirthAI/hyperflow), [LightX2V Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) and [LMS Sharp](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI). [DeepBeepMeep](https://huggingface.co/DeepBeepMeep/MiniMax-H3) provides the BF16 repacks.
- Thanks to [LBH-123-AI](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) for the H3 latent upscaler work and [rdh9616](https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate) for inspiring the strength control, split workflow and recovery options.

## License

The node pack code uses [GPL-3.0-or-later](LICENSE). Weights are separate downloads. See the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) and the notices in each model repository.
