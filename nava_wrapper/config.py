"""Builds the ``cfg`` dict consumed by ``AudioVideoPipeline.create``.

This mirrors upstream ``configs/nava.yaml`` but (a) injects absolute paths so it
works regardless of ComfyUI's CWD, and (b) leaves the training-only keys out
where they are not read during inference.
"""

from .paths import JOINT_CONFIG_PATH, bundle_paths


def build_cfg(bundle_dir=None, modality="audio_video", use_bf16=True):
    """Return an inference ``cfg`` dict for the given weight bundle.

    Args:
        bundle_dir: weight bundle dir (abs, or relative to ComfyUI/models).
        modality: one of ``audio_video`` / ``audio`` / ``video``.
        use_bf16: bf16 vs fp16 master dtype.
    """
    p = bundle_paths(bundle_dir)

    cfg = {
        "model_type": "NAVA",
        "modality": modality,
        # model_id is only consulted in the non-personalized scheduler branch,
        # which we never hit (scheduler_personalized=True). Keep a harmless value.
        "model_id": "unused-nava",
        "use_bf16": use_bf16,
        "audio_latent_ch": 128,
        "video_latent_ch": 48,
        "patch_size": 2,
        "image_size": 960,
        "log_width": 1280,
        "log_height": 704,
        "lambda_ddpm": 1.0,
        "pipeline": "nava_src.pipeline_nava.AudioVideoPipeline",
        "scheduler_personalized": True,
        "scheduler_unipc": True,
        "use_loss_reweight": True,
        "attention_only": False,
        "use_mmdit_model": True,
        "audio_loss_coff": 0.2,
        "vision_loss_coff": 1,
        # ----- guidance defaults (overridable per-run by the sampler node) -----
        "video_guidance_scale": 3.0,
        "audio_guidance_scale": 2.0,
        "video_align_guidance_scale": 3.0,
        "audio_align_guidance_scale": 2.0,
        "masking_modality_prob": 0.2,
        "align_3d_cfg": True,
        "i2v_mode_prob": 0.5,
        "no_split_norm_ffn": True,
        "timbre_cfg": True,
        "timbre_align_guidance_scale": 3.0,
        "spatial_downsample": 16,
        "data": {
            "audio_tokens_per_sec": 25,
            "video_fps": 24,
            "video_min_frames": 33,
            "video_max_frames": 400,
            "video_tgt_frames": 121,
            "min_audio_duration": 0.0,
            "max_audio_duration": 10.0,
            "add_spk_emb": True,
            "spk_emb_prob": 0.9,
            "use_speech_special_token": False,
            "use_local_vae": True,
            "use_precomputed": False,
        },
        "model": {
            "shift": 5,
            "shift_audio": 5,
            "num_train_timesteps": 1000,
            "gradient_checkpointing": False,  # off for inference
            "cross_gate": False,
            "cross_1d_rope": False,
            "joint_config": JOINT_CONFIG_PATH,
            "ckpt_dir": p["ckpt_dir"],
            "audio_vae_ckpt_dir": p["audio_vae_ckpt_dir"],
        },
        "seed": 42,
        "flow": True,
        "amp_dtype": "bf16" if use_bf16 else "fp16",
        # When both modalities are present the upstream entrypoint sets this so
        # the backbone is built on the meta device then materialised by the
        # checkpoint load (saves a transient full-precision copy in RAM).
        "init_from_meta": ("video" in modality and "audio" in modality),
    }
    return cfg
