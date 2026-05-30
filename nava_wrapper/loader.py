"""Build and configure the NAVA ``AudioVideoPipeline`` for inference.

Public entry point: :func:`load_nava_pipeline`.
"""

import os
import sys
import time

import torch

from .paths import PACKAGE_ROOT, check_bundle, bundle_paths
from .config import build_cfg
from .offload import apply_group_offload


def _ensure_importable():
    """Put the package root on ``sys.path`` so ``import nava_src`` resolves."""
    if PACKAGE_ROOT not in sys.path:
        sys.path.insert(0, PACKAGE_ROOT)


class NavaPipeWrapper:
    """Thin container handed between ComfyUI nodes.

    Holds the live pipeline plus the metadata the sampler node needs (device,
    dtype, modality, offload flags).
    """

    def __init__(self, pipe, device, dtype, modality, cfg, offload_flags):
        self.pipe = pipe
        self.device = device
        self.dtype = dtype
        self.modality = modality
        self.cfg = cfg
        self.offload_flags = offload_flags

    @property
    def audio_vae(self):
        return self.pipe.audio_vae

    @property
    def video_vae(self):
        return self.pipe.video_vae


def _load_state_dict(ckpt_path):
    """Load the backbone checkpoint (``.safetensors`` weights-only or ``.ckpt``)."""
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(ckpt_path, device="cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", mmap=True)
    return ckpt["state_dict"]


def load_nava_pipeline(
    bundle_dir=None,
    modality="audio_video",
    use_bf16=True,
    t5_offload=True,
    group_offload=True,
    offload_group_size=1,
    device=None,
    verbose=True,
):
    """Construct the pipeline, load weights, and apply offload settings.

    Returns a :class:`NavaPipeWrapper`.
    """
    _ensure_importable()

    ok, missing, paths = check_bundle(bundle_dir)
    if not ok:
        raise FileNotFoundError(
            "NAVA weight bundle incomplete at '{}'. Missing: {}. "
            "Run the downloader (NAVADownloadModels node or "
            "nava_wrapper.download.download_bundle).".format(paths["base"], missing)
        )

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif isinstance(device, str):
        device = torch.device(device)

    dtype = torch.bfloat16 if use_bf16 else torch.float16

    cfg = build_cfg(bundle_dir=bundle_dir, modality=modality, use_bf16=use_bf16)

    import importlib

    module_path, class_name = cfg["pipeline"].rsplit(".", 1)
    PipelineClass = getattr(importlib.import_module(module_path), class_name)

    def log(msg):
        if verbose:
            print(f"[scg-NAVA] {msg}")

    t0 = time.time()
    log(f"Building pipeline (modality={modality}, device={device}, dtype={dtype})...")
    pipe = PipelineClass.create(
        model_id=cfg["model_id"],
        use_bf16=cfg["use_bf16"],
        audio_latent_ch=cfg["audio_latent_ch"],
        video_latent_ch=cfg["video_latent_ch"],
        lambda_ddpm=cfg["lambda_ddpm"],
        cfg=cfg,
        device=device,
    )
    log(f"Pipeline components built in {time.time() - t0:.1f}s. Loading backbone weights...")

    t1 = time.time()
    state_dict = _load_state_dict(paths["backbone"])
    missing_keys, unexpected_keys = pipe.model.load_state_dict(state_dict, strict=False)
    del state_dict
    import gc

    gc.collect()
    log(
        f"Backbone loaded in {time.time() - t1:.1f}s "
        f"(missing={len(missing_keys)}, unexpected={len(unexpected_keys)})."
    )

    pipe = pipe.to(device)
    pipe.model.eval()
    pipe.model.backbone.set_rope_params()

    pipe._t5_offload = bool(t5_offload)
    pipe._group_offload = bool(group_offload)

    if t5_offload:
        pipe.text_model.model.to("cpu")
        torch.cuda.empty_cache()
        log("T5 CPU offload enabled (moves to GPU only during text encoding).")

    if group_offload:
        apply_group_offload(pipe.model.backbone, int(offload_group_size), device)
        total = (
            len(pipe.model.backbone.double_blocks)
            + len(pipe.model.backbone.single_blocks)
            + len(pipe.model.backbone.double_final_blocks)
        )
        log(f"DiT group offload enabled: {total} blocks, group_size={offload_group_size}.")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        log(f"CUDA mem allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    return NavaPipeWrapper(
        pipe=pipe,
        device=device,
        dtype=dtype,
        modality=modality,
        cfg=cfg,
        offload_flags={
            "t5_offload": bool(t5_offload),
            "group_offload": bool(group_offload),
            "offload_group_size": int(offload_group_size),
        },
    )
