# <img src="docs/images/icon-small.svg" width="26" height="26" alt=""> Open H3 Regenerate 2K on an RTX 5080

These measurements cover two clips and one saved full-width 2K latent. Each setting ran once. They help choose a starting point, but content, model placement and other applications affect speed and memory.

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

- Windows 11, RTX 5080 with 16 GB of VRAM, 64 GB of system RAM, ComfyUI 0.49.3 and PyTorch 2.13 with CUDA 13.0.
- Comfy-Org pruned INT8 ConvRot FL2VA or Ref2VA, Qwen3-VL 32B H3 NVFP4, FP16 H3 video VAE, optional 24-layer StreamRender decoder and MiniMax H3 Pro set to `auto`.
- One fresh Python process per sampling configuration using ComfyUI's model loaders. All sampling runs used `framing = preserve`, `draft_size = auto`, seed 42 and RGB input at 24 fps.
- Timings use synchronized GPU calls. Refine includes draft preparation, text and video encoding, latent upscaling and sampling. Decode includes decoder selection, any on-demand fast VAE loading, resizing and joining. Times exclude initial loader calls, file input, checkpoint I/O and MP4 export.
- Pixel comparisons use clamped RGB frames rounded to 8 bits before video compression. Each exported MP4 was decoded again to check dimensions, frame count and exact 24 fps presentation intervals.
