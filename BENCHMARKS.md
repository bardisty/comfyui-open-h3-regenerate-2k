# <img src="docs/images/icon-small.svg" width="26" height="26" alt=""> Open H3 Regenerate 2K on an RTX 5080

For the latest before-and-after results, see [pipeline performance](#pipeline-performance). The optimization tests use three paired trials per workload.

The workflow tests below cover two clips and one saved full-width 2K latent. Each workflow setting ran once. They help choose a starting point, but content, model placement and other applications affect speed and memory.

## How much should FL2VA redraw?

Start at **0.7** if the scene needs to stay recognizable. Try **0.8** for more detail and check small features. The three-step preset changed the background substantially on this clip. The node keeps the original schedule when `start_sigma` is zero.

| Three-step setting | Mean change from source | Refine | Fast decode | What changed at 2 seconds |
| --- | ---: | ---: | ---: | --- |
| 0.7 | 7.66 | 58.2 s | 7.3 s | Closest match for the overpass and bumper |
| 0.8 | 9.19 | 53.8 s | 7.7 s | The overpass remained, but the badge and plate changed |
| Preset (0.909375) | 14.43 | 51.7 s | 7.5 s | Houses replaced the overpass and the plate gained new markings |

All three runs used the same 90 frames at 1024 × 768, a 768 × 576 draft, the 768p preset and seed 42. H3 padded each run to 124 frames. The mean change measures the absolute per-channel RGB difference from the input across all 90 output frames, on a scale of 0 to 255. A lower number indicates closer pixels. It does not establish visual quality. The few seconds of timing variation are too small to infer a speed benefit from changing strength.

The prompt was “Vintage film footage of a red convertible driving along a highway, seen from the front. The camera tracks the car.”

## Choosing a decoder

**Auto** is useful with StreamRender installed. The fast decoder reduced decode time by about two thirds on both test shapes, with higher peak VRAM. The standard decoder is the default and also handles low-memory fallback.

| Output | Refine once | Standard | Fast | Decode speedup | Peak VRAM during decode, standard / fast | Mean difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p, 1440 × 1080 | 74.5 s | 39.9 s | 14.2 s | 2.81× | 10.85 / 15.38 GiB | 1.84 |
| 2K square, 1440 × 1440 | 86.6 s | 52.1 s | 16.8 s | 3.10× | 11.12 / 15.45 GiB | 1.73 |

Each row used FL2VA at 0.8 and the same 90-frame scene. The 1080p run kept all of the 4:3 input and resized the full 1440 × 1088 decoder output to 1440 × 1080. The square run used a 768 × 768 center section prepared before refinement. Each decoder read the same saved latent for its row after unloading models between runs. The difference compares the two decodes to each other on the same 0–255 scale. Speedups apply to decoding alone.

**Full-width 2K** behaved differently. For an existing 2560 × 1440 checkpoint with 124 frames, the fast decoder memory check estimated 17.7 GiB including a 1 GiB reserve, with 14.6 GiB available. Auto chose the standard VAE. Decoding took **85.0 seconds** and returned all 124 frames with the saved 32 kHz audio. This was a recovery test with no sampling or video export.

## Longer clips with IC

Leave **long_video** on **auto** as a starting point. It chose one pass on this 6.25-second portrait clip and cut refinement plus decoding time by 32% compared with forcing windows. Both runs returned 150 frames at 768 × 1280 and 24 fps.

| Mode | Internal frames | Refine | Fast decode and join | Combined |
| --- | --- | ---: | ---: | ---: |
| Auto | 158 | 81.85 s | 10.41 s | 92.26 s |
| Windows | 124 + 124 | 118.25 s | 17.27 s | 135.52 s |

The input was a 480 × 800 portrait clip sampled at 24 fps. Both runs used IC `up3`, sharpness 1, a blank prompt and a 384 × 640 draft. Windows started at frames 0 and 26. The node blended frames 69 through 80, counting from zero.

Over the 13 frame transitions into, through and out of the blend, mean absolute RGB change was 3.79 for windows and 4.16 for one pass. The largest individual transition in that interval was 7.29 for windows and 6.09 for one pass. At frame 75, the windowed version looked slightly softer around the eyes and mouth. Check joins by eye, especially during cuts or fast motion. Frame averages can miss local changes.

## Peak memory

| Run | GPU | Python process | Whole system RAM |
| --- | ---: | ---: | ---: |
| FL2VA 768p, 0.7 | 15.48 | 32.32 | 53.13 |
| FL2VA 768p, 0.8 | 15.52 | 32.44 | 54.10 |
| FL2VA 768p, preset | 15.55 | 32.43 | 54.74 |
| FL2VA 1080p, 4:3 | 15.53 | 36.20 | 58.58 |
| FL2VA 2K, square | 15.51 | 37.85 | 60.14 |
| IC 768p, one pass | 15.50 | 36.81 | 59.38 |
| IC 768p, two windows | 15.50 | 39.72 | 59.43 |
| 2560 × 1440 recovery, decode only | 11.11 | 6.86 | 25.52 |

All values are GiB. Samples were taken about every 200 ms from model loading through decoding, excluding export. GPU usage covers the entire card including the desktop. The Python column is the process working set. Whole system RAM includes that process and all other applications. Peaks can occur at different times. Do not treat these peaks as minimum hardware requirements.

## Test setup

These settings apply to the workflow tests above. The [pipeline comparison](#pipeline-performance) has its own test method.

- Windows 11, RTX 5080 with 16 GB of VRAM, 64 GB of system RAM, ComfyUI 0.49.3 and PyTorch 2.13 with CUDA 13.0.
- Comfy-Org pruned INT8 ConvRot FL2VA or Ref2VA, Qwen3-VL 32B H3 NVFP4, FP16 H3 video VAE, optional 24-layer StreamRender decoder and MiniMax H3 Pro set to `auto`.
- One fresh Python process per sampling configuration using ComfyUI's model loaders. All sampling runs used `framing = preserve`, `draft_size = auto`, seed 42 and RGB input at 24 fps.
- Timings use synchronized GPU calls. Refine includes draft preparation, text and video encoding, latent upscaling and sampling. Decode includes decoder selection, any on-demand fast VAE loading, resizing and joining. Times exclude initial loader calls, file input, checkpoint I/O and MP4 export.
- Pixel comparisons use clamped RGB frames rounded to 8 bits before video compression. Each exported MP4 was decoded again to check dimensions, frame count and exact 24 fps presentation intervals.

## Pipeline performance

On this RTX 5080, the **150-frame FL2VA render finished 13.3 seconds sooner** with the optimized pipeline. Median time fell from 179.4 to 166.1 seconds (7.4%) across three pairs of runs. All three pairs showed a reduction. Decoding and joining the two windows accounted for most of the saving.

The five-second clip fit into one window. Its first run and warm repeat each took about 0.2 seconds longer at the median, well within the variation between runs.

<p align="center">
  <a href="docs/images/benchmarks.png"><img src="docs/images/benchmarks.png" width="840" alt="Median times before and after the pipeline changes on an RTX 5080. The tables below give the timings and output comparisons."></a>
</p>

| Workload | Before | After | Change in median |
| --- | ---: | ---: | ---: |
| 5-second FL2VA clip, first run | 122.2 s | 122.4 s | 0.2 s more |
| 5-second FL2VA clip, repeat | 115.0 s | 115.2 s | 0.2 s more |
| Two-window FL2VA render | 179.4 s | 166.1 s | 13.3 s less |
| Decode and join only, two windows | 43.7 s | 32.0 s | 11.6 s less |
| Ref2VA IC sampling only | 79.0 s | 75.1 s | 4.0 s less |
| Standard VAE decode, 17 frames | 9.17 s | 1.37 s | 7.79 s less |
| Lip-sync protection, static mask | 1.61 s | 0.62 s | 0.99 s less |

The two-window render includes decoding and joining. The other stage tests use separate inputs. We calculated the changes before rounding the medians. The IC sampling test varied enough that the optimized version was slightly slower in one pair.

### Output comparison

The full renders differed. We compared the RGB values of every pixel before compression, with the same seed and prompt on both versions. Each pair gave the same mean absolute difference for its clip.

| First render | Frames compared | Mean absolute difference per channel (0–255) |
| --- | ---: | ---: |
| Five-second clip | All 120 | 1.55 |
| Two windows | All 150 | 0.76 |

These averages measure similarity. They cannot tell you which render looks better.

For the standard VAE alone, all 11 tested frame ranges matched the corresponding frames of a full decode pixel for pixel. The three paired 17-frame decodes also matched exactly.

<details>
<summary>Individual timings and test method</summary>

Each cell lists three timings in seconds. Values in the same position form a pair.

| Workload | Before (s) | After (s) |
| --- | ---: | ---: |
| 5-second FL2VA clip, first run | 121.425 / 122.164 / 123.173 | 122.893 / 122.369 / 120.533 |
| 5-second FL2VA clip, repeat | 116.713 / 114.809 / 114.975 | 117.199 / 115.219 / 114.514 |
| Two-window FL2VA render | 179.428 / 181.551 / 179.140 | 164.743 / 166.137 / 167.929 |
| Decode and join only, two windows | 43.676 / 47.226 / 43.615 | 31.721 / 32.838 / 32.033 |
| Ref2VA IC sampling only | 85.140 / 75.902 / 79.025 | 74.679 / 75.054 / 79.248 |
| Standard VAE decode, 17 frames | 9.474 / 9.166 / 9.165 | 1.319 / 1.373 / 1.371 |
| Lip-sync protection, static mask | 1.626 / 1.614 / 1.598 | 0.620 / 0.619 / 0.624 |

- **Versions.** We compared the original pipeline (`2d0acd2`) with the optimized pipeline (`fbcc60e`) on an RTX 5080 with 16 GB of VRAM, 64 GB of system RAM, ComfyUI 0.49.3 with DynamicVRAM and PyTorch 2.13.0+cu130. Each pair ran sequentially. The order reversed for the second pair.
- **Timing.** Each revision started in a fresh Python process for each trial. The repeat reused the first run’s models in the same process. The OS file cache stayed enabled. We synchronized CUDA before and after each timed GPU call. Full renders include refinement and standard decoding, excluding initial model loader calls and MP4 export.
- **FL2VA.** We used the bundled [hummingbird clip](docs/examples/hummingbird.mp4) at 24 fps, the 768p preset, original framing, INT8 ConvRot weights, the NVFP4 encoder, the FP16 video VAE and seed 42. The 120-frame run used three steps, automatic window selection and the default recovery checkpoint. For 150 frames, we appended frames 118 through 89 in reverse order (counting from zero), forced two overlapping windows and used two steps with checkpointing off. The output was 1344 × 756 in both cases.
- **Prompts.** The five-second clip used “A hummingbird perched against green forest foliage turns its head in warm sunlight.” The two-window clip used “A vibrant hummingbird hovers beside bright blossoms in sunlit garden greenery, crisp feathers and natural motion.”
- **Stage tests.** Ref2VA IC used the final two steps of `up3` with sharpness 1.0, fixed synthetic latents and text embeddings at the 768p preset. The short decode returned the first 17 frames from a 37-token synthetic latent at 768 × 512. Lip-sync protection used 120 frames, a blank 1080p destination and one fixed 192 × 96 mask. Short decoding and lip-sync protection each had one untimed warm-up per process.

</details>
