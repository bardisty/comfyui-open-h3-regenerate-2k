# Changelog

**Unreleased**

Open H3 now skips unused frames during standard VAE decoding and processes long videos one stage at a time across windows. On an RTX 5080, the 150-frame FL2VA test at 768p took 13.3 seconds less at the median. The five-second clip took about the same time as before.

- The two-window render took **166.1 seconds**, down from 179.4 seconds across three paired trials. Decoding and joining the windows accounted for most of the improvement.
- All 11 standard VAE decode tests matched pixel for pixel. Full renders showed small RGB differences.
- Lip-sync protection now reuses the mask across frames when you supply a single mask.

![Render times and output comparisons on an RTX 5080 with 16 GB of VRAM](https://raw.githubusercontent.com/bardisty/comfyui-open-h3-regenerate-2k/62478e2fc59a2520af91556056991783fac1f8a0/docs/images/benchmarks.png)

[See individual timings and test settings](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/blob/62478e2fc59a2520af91556056991783fac1f8a0/BENCHMARKS.md#pipeline-performance)

## 0.1.1

Security and reliability fixes for Preflight, saved checkpoints and model downloads.

- **Open H3 Preflight** no longer runs out of memory on a tiny video with a damaged or crafted frame rate. It reports the estimated passes and disk space as usual.
- **Load Open H3 Checkpoint** accepts only the name of a saved checkpoint. On Windows, a crafted workflow could pass a network path and make ComfyUI contact that server.
- Model downloads stop as soon as they exceed the expected size, and the partial file is deleted.

[Installation and examples](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/tree/v0.1.1#installation) | [All changes](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/compare/v0.1.0...v0.1.1)

## 0.1.0

Refine an existing video up to 4K with FL2VA or Ref2VA IC. Check the clip and available disk space before rendering, keep the original framing and soundtrack, and recover a saved render if decoding fails.

### First run

- Open **Download Open H3 Models** for a complete install. ComfyUI also offers direct downloads for missing loader files in the examples. If INT8 is your only H3 32B text encoder, the examples select it automatically and skip the 15.7 GB NVFP4 download.
- Start with **Open H3 Regenerate 2K** for short shots or **Open H3 Regenerate 2K IC** for clips with at least 113 frames at 24 fps. Both start at 768p. Output is always 24 fps.
- Try the bundled hummingbird clip in either starter workflow. The two ready-to-run hummingbird demos use [MiniMax H3 Pro](https://github.com/bardisty/comfyui-minimax-h3-pro) for fast sampling.

### Refinement and recovery

- Choose 768p, 1080p, 2K or 4K. Adjust how much FL2VA redraws or use IC to keep movement and faces closer to the source.
- Check frame count, audio, output dimensions, estimated passes and disk space with **Open H3 Preflight**. Longer videos use overlapping passes.
- Try a different decoder on saved latents or use **Open H3 Recover Video** to resume after a decoding failure.

[Installation and examples](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/tree/v0.1.0#installation) | [Benchmarks](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/blob/v0.1.0/BENCHMARKS.md)
