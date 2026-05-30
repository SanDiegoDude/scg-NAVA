"""Construct the inference ``batch`` dict and run ``pipe.sample``.

We bypass the upstream ``T2AVDataset`` + ``collate_fn`` and assemble the single
sample directly, because in ComfyUI the inputs (prompt, optional first-frame
IMAGE, optional speaker refs) arrive as tensors/strings rather than file paths.

The values placed in ``video_latents`` / ``audio_latents`` are *only used for
their shape* inside ``sample`` (the real latents are re-drawn as noise), so we
fill them with cheap zero tensors of the correct length.
"""

import math

import torch
import torch.nn.functional as F


def _video_duration(frames_latent, fps):
    """Pixel duration (seconds) for a given latent frame count (4N+1 rule)."""
    return ((frames_latent - 1) * 4 + 1) / fps


def encode_first_frame(pipe_wrapper, image_bhwc, height, width):
    """Encode a ComfyUI IMAGE first frame to a Wan latent ``[1, h, w, 48]``.

    ``image_bhwc`` is ComfyUI's IMAGE layout [B, H, W, C] in [0, 1]. We take the
    first image, resize to (height, width), normalise to [-1, 1] and run the
    Wan VAE encoder.
    """
    img = image_bhwc[0:1]  # [1, H, W, C]
    img = img.permute(0, 3, 1, 2).float()  # [1, C, H, W]
    img = F.interpolate(img, size=(height, width), mode="bilinear", align_corners=False)
    img = img * 2.0 - 1.0  # [0,1] -> [-1,1]
    latent = pipe_wrapper.video_vae.encode(img).latent_dist.sample()  # [1, h, w, 48]
    return latent


def build_batch(
    pipe_wrapper,
    prompt,
    modality,
    width=704,
    height=704,
    frames=13,
    fps=24,
    audio_tokens_per_sec=25,
    spatial_downsample=16,
    first_frame_image=None,
    spk_embeds=None,
):
    """Assemble the single-sample batch dict consumed by ``pipe.sample``.

    Returns ``(batch, is_i2v)``.
    """
    has_video = "video" in modality
    has_audio = "audio" in modality

    batch = {"captions": [prompt]}

    is_i2v = False
    if has_video:
        if first_frame_image is not None:
            first_latent = encode_first_frame(pipe_wrapper, first_frame_image, height, width)
            h_lat, w_lat = int(first_latent.shape[1]), int(first_latent.shape[2])
            batch["first_frames"] = [first_latent]
            is_i2v = True
        else:
            h_lat, w_lat = height // spatial_downsample, width // spatial_downsample
            batch["first_frames"] = None

        t_h_w = (int(frames), int(h_lat), int(w_lat))
        batch["t_h_w_list"] = [t_h_w]
        # Shape-only placeholder so ``has_video`` is True; values are unused.
        batch["video_latents"] = torch.zeros((1, 1, 48), dtype=torch.float32)

    if has_audio:
        duration = _video_duration(frames, fps) if has_video else _video_duration(frames, fps)
        audio_len = max(1, math.ceil(duration * audio_tokens_per_sec))
        # List of one [audio_len, C] tensor: only its length is read.
        batch["audio_latents"] = [torch.zeros((audio_len, 48), dtype=torch.float32)]
        # spk_embeds: list of [1, 192] tensors, or None.
        if spk_embeds:
            batch["spk_embs"] = [list(spk_embeds)]
        else:
            batch["spk_embs"] = None

    return batch, is_i2v


@torch.no_grad()
def run_sample(
    pipe_wrapper,
    batch,
    is_i2v,
    num_steps=50,
    video_guidance_scale=3.0,
    audio_guidance_scale=2.0,
    video_align_guidance_scale=3.0,
    audio_align_guidance_scale=2.0,
    align_3d_cfg=True,
    timbre_cfg=False,
    timbre_align_guidance_scale=3.0,
    vae_tiling=False,
    vae_tile_size=(22, 40),
    vae_tile_stride=(14, 26),
):
    """Run the denoising + decode loop. Returns ``(imgs, audio_list)``."""
    pipe = pipe_wrapper.pipe
    device = pipe_wrapper.device
    dtype = pipe_wrapper.dtype

    offload_backbone = pipe_wrapper.offload_flags["t5_offload"] or pipe_wrapper.offload_flags[
        "group_offload"
    ]

    amp_ctx = torch.autocast(device_type="cuda", dtype=dtype) if device.type == "cuda" else _nullctx()
    with amp_ctx:
        imgs, audio_list = pipe.sample(
            batch,
            num_steps=num_steps,
            audio_guidance_scale=audio_guidance_scale,
            video_guidance_scale=video_guidance_scale,
            align_3d_cfg=align_3d_cfg,
            audio_align_guidance_scale=audio_align_guidance_scale,
            video_align_guidance_scale=video_align_guidance_scale,
            is_i2v=is_i2v,
            timbre_cfg=timbre_cfg,
            timbre_align_guidance_scale=timbre_align_guidance_scale,
            offload_backbone=offload_backbone,
            tiled_vae=vae_tiling,
            vae_tile_size=tuple(vae_tile_size),
            vae_tile_stride=tuple(vae_tile_stride),
        )
    return imgs, audio_list


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def video_to_comfy_image(imgs):
    """Convert ``sample`` video output to a ComfyUI IMAGE tensor [T, H, W, 3].

    ``imgs`` is [B, T, 3, H, W] in [-1, 1]; we take sample 0 and emit frames as
    the batch dimension (ComfyUI treats a frame stack as an image batch).
    """
    if imgs is None:
        return None
    vid = imgs[0]  # [T, 3, H, W]
    vid = torch.clamp((vid.float() + 1.0) / 2.0, 0.0, 1.0)
    vid = vid.permute(0, 2, 3, 1).contiguous()  # [T, H, W, 3]
    return vid.cpu()


def audio_to_comfy_audio(audio_list):
    """Convert ``sample`` audio output to a ComfyUI AUDIO dict.

    ``audio_list[0]`` is ``{"waveform": [C, L] or [L], "sample_rate": int}``.
    ComfyUI AUDIO expects ``{"waveform": [B, C, L], "sample_rate": int}``.
    """
    if not audio_list:
        return None
    aud = audio_list[0]
    waveform = aud["waveform"].float()
    peak = waveform.abs().max().clamp(min=1e-12)
    waveform = (waveform * (0.95 / peak)).clamp(-1.0, 1.0)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)  # [1, L]
    waveform = waveform.unsqueeze(0)  # [1, C, L]
    return {"waveform": waveform.cpu(), "sample_rate": int(aud["sample_rate"])}
