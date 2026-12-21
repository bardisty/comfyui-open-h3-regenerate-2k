# <img src="docs/images/icon-small.svg" width="26" height="26" alt=""> Open H3 Regenerate 2K on an RTX 5080

## Pipeline performance

| FL2VA at 768p | Before | After | Time change | Mean RGB difference |
| --- | ---: | ---: | ---: | ---: |
| 5 s, 1 window | 122.2 s | 122.4 s | +0.2% | 1.55/255 |
| 6.25 s, 2 windows | 179.4 s | 166.1 s | −7.4% | 0.76/255 |
| 30 s, 6 windows | 541.1 s | 531.2 s | −1.8% | 0.79/255 |

The first two rows show medians from three paired trials. The 30-second loop had **one paired trial**.

<details>
<summary>Where the time went and how the outputs compare</summary>

The five-second render was essentially unchanged. The two-window render saved **13.3 s**, including 11.6 s in decoding and joining. Its 98-frame overlap let the decoder skip unused chunks.

### 30-second FL2VA render

The six windows overlapped by just 4–5 frames per join. Both versions decoded all 222 latent tokens. Of the **9.9 s** saved, 7.8 s came before decoding.

### Output comparison

Mean RGB difference measures pixel similarity across all uncompressed frames using the absolute change per channel. All 11 standard VAE frame ranges matched a full decode pixel for pixel. All three 17-frame pairs also matched exactly.

</details>

<details>
<summary>Individual timings and test setup</summary>

Seconds per trial, paired by position. Run order reversed for the middle pair.

| Workload | Before (s) | After (s) |
| --- | ---: | ---: |
| 5 s, first run | 121.425 / 122.164 / 123.173 | 122.893 / 122.369 / 120.533 |
| 5 s, repeat | 116.713 / 114.809 / 114.975 | 117.199 / 115.219 / 114.514 |
| 6.25 s, full render | 179.428 / 181.551 / 179.140 | 164.743 / 166.137 / 167.929 |
| 6.25 s, decode and join | 43.676 / 47.226 / 43.615 | 31.721 / 32.838 / 32.033 |
| Ref2VA IC sampling | 85.140 / 75.902 / 79.025 | 74.679 / 75.054 / 79.248 |
| 17-frame decode | 9.474 / 9.166 / 9.165 | 1.319 / 1.373 / 1.371 |
| Lip-sync protection | 1.626 / 1.614 / 1.598 | 0.620 / 0.619 / 0.624 |

### Test setup

- Windows 11, RTX 5080 (16 GB), 64 GB RAM, ComfyUI 0.49.3, PyTorch 2.13, CUDA 13.0.
- INT8 ConvRot FL2VA or Ref2VA, Qwen3-VL 32B H3 NVFP4, FP16 H3 VAE, seed 42, original framing, 24 fps.
- Pipeline tests compared `2d0acd2` and `fbcc60e` with DynamicVRAM and the standard VAE. Each trial used a fresh process with OS caching enabled. Warm repeats reused loaded models.
- Workflow tests ran once per setting with MiniMax H3 Pro on `auto` and optional 24-layer StreamRender.
- CUDA-synchronized timings exclude initial model loading and MP4 export. Workflow timings also exclude input and checkpoint I/O.

### Pipeline inputs

- **[Hummingbird](docs/examples/hummingbird.mp4), 1344 × 756 output.** The 120-frame test used three steps, automatic windows and default checkpointing. The 150-frame test appended frames 118–89 in reverse, with two steps, forced windows and checkpointing off. The 720-frame loop alternated forward and reverse with the 150-frame settings.
- **Prompt, 120 frames.** “A hummingbird perched against green forest foliage turns its head in warm sunlight.”
- **Prompt, longer clips.** “A vibrant hummingbird hovers beside bright blossoms in sunlit garden greenery, crisp feathers and natural motion.”
- **Stage tests.** IC used synthetic inputs at 768p, sharpness 1 and the last two `up3` steps. The 17-frame decode used 37 synthetic latent tokens at 768 × 512. Lip-sync used 120 frames, a blank 1080p target and a fixed 192 × 96 mask. The last two tests each had one warm-up.

</details>

<details>
<summary>FL2VA strength and IC windowing</summary>

### How much should FL2VA redraw?

| Three-step setting | RGB change | Refine | Fast decode | What changed at 2 seconds |
| --- | ---: | ---: | ---: | --- |
| 0.7 | 7.66 | 58.2 s | 7.3 s | Overpass and bumper preserved |
| 0.8 | 9.19 | 53.8 s | 7.7 s | Badge and plate changed |
| Preset (0.909375) | 14.43 | 51.7 s | 7.5 s | Houses replaced the overpass |

Each setting ran once at 768p with a 768 × 576 draft and 90 frames at 1024 × 768, padded to 124. RGB change is the mean absolute difference per channel from the input (0–255).

The prompt was “Vintage film footage of a red convertible driving along a highway, seen from the front. The camera tracks the car.”

### Longer clips with IC

| Mode | Internal frames | Refine | Fast decode and join | Combined |
| --- | --- | ---: | ---: | ---: |
| Auto | 158 | 81.85 s | 10.41 s | 92.26 s |
| Windows | 124 + 124 | 118.25 s | 17.27 s | 135.52 s |

On this portrait clip, `long_video = auto` saved 32% in one pass. Both runs used 150 frames at 768 × 1280, a 384 × 640 draft, `up3`, sharpness 1 and a blank prompt.

Across the blend (frames 69–80), frame-to-frame RGB change averaged 3.79 with windows and 4.16 with one pass. Peaks were 7.29 and 6.09. At frame 75, the eyes and mouth looked slightly softer with windows.

</details>

## Choosing a decoder

<details>
<summary>StreamRender decoded 2.8–3.1× faster at 1080p and square 2K. Full-width 2K used the standard VAE.</summary>

| Output | Refine once | Standard | Fast | Speedup | VRAM (GiB), standard / fast | Mean RGB difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p, 1440 × 1080 | 74.5 s | 39.9 s | 14.2 s | 2.81× | 10.85 / 15.38 | 1.84/255 |
| 2K square, 1440 × 1440 | 86.6 s | 52.1 s | 16.8 s | 3.10× | 11.12 / 15.45 | 1.73/255 |

Each decoder used the same saved latent per row (90 frames, FL2VA 0.8). The 1080p output preserved the 4:3 frame. The square used a center crop.

At 2560 × 1440, StreamRender needed an estimated 17.7 GiB including reserve, with 14.6 GiB available. The `auto` setting fell back to the standard VAE, recovering 124 frames and 32 kHz audio in 85.0 s.

</details>

## Peak memory

<details>
<summary>15.55 GiB of VRAM on the convertible clip and 63.80 GiB of system RAM on the 30-second loop, including other applications.</summary>

| Run | GPU (GiB) | Python process (GiB) | System RAM (GiB) |
| --- | ---: | ---: | ---: |
| FL2VA 768p, 0.7 | 15.48 | 32.32 | 53.13 |
| FL2VA 768p, 0.8 | 15.52 | 32.44 | 54.10 |
| FL2VA 768p, preset | 15.55 | 32.43 | 54.74 |
| FL2VA 1080p, 4:3 | 15.53 | 36.20 | 58.58 |
| FL2VA 2K, square | 15.51 | 37.85 | 60.14 |
| IC 768p, one pass | 15.50 | 36.81 | 59.38 |
| IC 768p, two windows | 15.50 | 39.72 | 59.43 |
| 2560 × 1440 recovery, decode only | 11.11 | 6.86 | 25.52 |
| 30 s loop, before | 15.48 | 48.18 | 63.50 |
| 30 s loop, after | 15.45 | 49.52 | 63.80 |

Samples every 200 ms covered loading through decoding for the workflow tests and rendering alone for the 30-second loop. System RAM includes the Python working set.

</details>
