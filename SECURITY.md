# Security

## Reporting

Report vulnerabilities privately through [GitHub's private vulnerability reporting](https://github.com/bardisty/comfyui-open-h3-regenerate-2k/security/advisories/new), not in a public issue.

Only the latest release is supported. Fixes ship as a new version rather than a patch to an older release.

## Threat model

Open H3 Regenerate 2K runs inside your ComfyUI server. It needs no API key and adds no scripts or server routes to ComfyUI. Your videos and prompts stay on the machine that runs it. The main trust boundaries are:

- **Model downloads.** The pack connects only to `huggingface.co`, and only when you choose **download missing** in **Download Open H3 Models** or turn on `download_missing` on a node. Each file comes from a pinned commit. Its size and SHA-256 hash have to match before the file gets its final name. A way to install a file that fails those checks is a bug.
- **Model files you supply.** Weights are read as safetensors, never as pickles, so a model file can't run code. Files with another name than the pinned ones load without a hash check, and setup reports them as "Alternate file, unverified". The **verify** action hashes the files that have the pinned names.
- **Recovery checkpoints.** The refiners save the sampled latents, with the clip's audio, in `ComfyUI/output/open_h3_latents/` before they decode them. The combined refiners delete the file after a successful decode unless `checkpoint` is set to **keep**. **Open H3 Refine Latent** keeps it. **Load Open H3 Checkpoint** loads a file from that folder by name. It refuses paths, so a workflow that gets it to open a file anywhere else is a bug.
- **Video files.** PyAV, which ComfyUI ships, decodes the videos you load. Keep ComfyUI up to date to get its fixes.

Anyone who can queue workflows on your ComfyUI server can start downloads, fill the disk and use the GPU. Don't expose ComfyUI to a network you don't trust.
