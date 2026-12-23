# Changelog

## 0.1.3

Long videos no longer fade from one window to the next, and long clips need less system RAM. Wrong settings stop a render before the models load, a full disk stops it before sampling, and downloads resume by themselves after a dropped connection.

### Long videos

- Each window now continues from the finished end of the one before it. Before, each one made up its own small details, and you could see a half-second fade where two windows met. On an RTX 5080 at 768p with the default three steps, 8.5 to 24% of pixels used to differ strongly between two windows' versions of the same frames. Now it's under 0.1%. [Measurements and known limits](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/pull/18)
- With the same seed and settings, videos that need more than one window will look a little different from 0.1.2. Some lengths also need one more window. An exact minute takes 13 instead of 12.
- If an MP4, MOV, MKV or WebM clip would fill more than half of your free system RAM, the refiner reads it in parts. In a test with 10 seconds of 1080p, memory use peaked at 5.6 GB instead of 11.3 GB. A few files can't be split cleanly, so they are still read in full.

### Fewer wasted renders

- The refiners check your prompt, settings, clip length and adapters before ComfyUI loads about 42 GB of models.
- **Open H3 Regenerate 2K** and the IC node claim temporary disk space for results of 4 GB or more before sampling. A full disk used to end the render after all the sampling was done.
- **Open H3 Preflight** shows how much system RAM your clip needs and how much is free.

### Recovery

- If decoding fails, the error names the saved checkpoint and the Recover Video workflow.
- **Load Open H3 Checkpoint** can load the latest checkpoint for you, and Recover Video now does. New checkpoint names include the output size and length. Checkpoints from 0.1.2 still load.
- A failed render frees its RAM and temporary files right away.

### Downloads and settings

- Model downloads retry after a dropped connection and continue where they stopped. One progress bar covers the whole set.
- The progress bar moves during standard VAE decoding, and warnings stay in the node's final text.
- **Regeneration strength** is no longer hidden under Advanced on the FL2VA refiner. Resolutions are listed from 768p to 4K.
- The example workflows add the resolution and main settings to output filenames.

Saved workflows keep their settings.

[Installation and examples](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/tree/v0.1.3#installation) | [All changes](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/compare/v0.1.2...v0.1.3)

## 0.1.2

Open H3 now skips unused chunks during standard VAE decoding and processes long videos one stage at a time across windows.

- On an RTX 5080, median render time fell from 179.4 s to 166.1 s for two windows. The single-window render was essentially unchanged.
- All 11 standard VAE decode tests matched pixel for pixel. Full renders showed small RGB differences.

[Timings and test settings](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/blob/v0.1.2/BENCHMARKS.md#pipeline-performance) | [All changes](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/compare/v0.1.1...v0.1.2)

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
