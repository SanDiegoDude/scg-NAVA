# scg-NAVA

ComfyUI wrapper nodes for **NAVA** — *Native Audio-Visual Alignment for Generation*
([ernie-research/NAVA](https://github.com/ernie-research/NAVA)), a 6.3B
Wan2.2-based MMDiT that jointly generates synchronized **video + audio** (scene
sound and multi-speaker speech) from a text prompt, with optional first-frame
image conditioning and reference-voice timbre control.

This pack wraps the upstream `nava_src` inference pipeline directly rather than
re-implementing it, and exposes the memory-offload knobs as node inputs so the
same graph can run on a 24 GB GPU (reduced settings) or a big-RAM machine.

## Nodes

- **NAVA Download Models** — pulls the ~40 GB weight bundle into `ComfyUI/models/NAVA`.
- **NAVA Model Loader** — builds the pipeline (backbone + Wan VAE + LTX audio VAE + umT5),
  with toggles for `t5_offload`, `block_swap` (DiT block-swap / group offload) and
  `block_swap_group_size`. Outputs `NAVA_PIPE`.
- **NAVA Speaker Reference** *(optional)* — turns a reference `AUDIO` clip into a
  speaker embedding (`NAVA_SPK`) for timbre control. Chain up to two into the sampler;
  each binds in order to a `<S>...<E>` speech span in the prompt.
- **NAVA Sampler** — prompt (+ optional `first_frame` IMAGE, `spk_1`/`spk_2`) →
  `IMAGE` (frame stack) + `AUDIO`.

## Weights

Everything is downloaded into a single directory in the layout the upstream
loader expects:

```
ComfyUI/models/NAVA/
  NAVA.safetensors                 # 25 GB backbone (fp32 on disk -> bf16 in VRAM)
  Wan2.2-TI2V-5B/
    Wan2.2_VAE.pth                 # video VAE
    models_t5_umt5-xxl-enc-bf16.pth# umT5-xxl text encoder (~11 GB)
    google/umt5-xxl/{spiece.model,tokenizer.json}
  params/LTX2/ltx-2.3-22b-dev_audio_vae.safetensors  # audio VAE
```

The ReDimNet speaker encoder is fetched automatically via `torch.hub` on first
use (needs network access once).

## Memory notes (read before running on a 24 GB card)

NAVA's own published figures at 704×1280 / 37 frames are **80 GB** (baseline),
**48 GB** (T5 offload), **42 GB** (T5 + block-swap + VAE tiling) — all on H100s.
None of those fit in 24 GB at full resolution. On a 4090:

- Keep `t5_offload`, `block_swap` on, and `block_swap_group_size = 1`.
- Enable `vae_tiling` in the sampler.
- Use **reduced** `width`/`height` and a small `frames` count (latent frames;
  pixel frames = `(frames-1)*4+1`).
- Block-swap pins the backbone (~12.6 GB bf16) in **system RAM**, and T5 offload
  adds ~11 GB. Make sure the host has that RAM free, or run on the big-RAM box.
  Loading the 25 GB fp32 checkpoint also transiently needs a lot of host RAM.

Quality note: NAVA is trained on Chinese dense captions and expects a prompt
rewrite step for best results. A rewrite node is planned; for now, detailed
cinematic prompts (optionally in Chinese) work best. Speech lines go in
`<S>...<E>` spans.

## Status

Early WIP. The pipeline plumbing is in place; expect iteration as it's validated
end-to-end on real weights.
