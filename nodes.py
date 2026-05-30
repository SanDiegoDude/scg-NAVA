"""ComfyUI nodes for NAVA (Native Audio-Visual Alignment) joint audio-video gen.

A thin wrapper around the upstream ``nava_src`` inference pipeline. Memory knobs
(T5 offload, DiT block-swap, VAE tiling) are exposed so the same graph runs on a
24 GB 4090 (reduced settings) or a big-RAM box (full settings).
"""

import torch

from .nava_wrapper.paths import check_bundle, DEFAULT_MODEL_SUBDIR
from .nava_wrapper import download as _dl
from .nava_wrapper import loader as _loader
from .nava_wrapper import inference as _inf
from .nava_wrapper import speaker as _spk

CATEGORY = "scg-NAVA"


def _round16(v):
    return max(16, int(round(v / 16) * 16))


def _placeholder_image():
    return torch.zeros((1, 64, 64, 3), dtype=torch.float32)


def _silent_audio(sample_rate=16000):
    return {"waveform": torch.zeros((1, 1, sample_rate), dtype=torch.float32), "sample_rate": sample_rate}


class NAVADownloadModels:
    """Download the ~40 GB NAVA weight bundle into ComfyUI/models/NAVA."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle_dir": ("STRING", {"default": DEFAULT_MODEL_SUBDIR}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "run"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True

    def run(self, bundle_dir):
        ok, missing, paths = check_bundle(bundle_dir)
        if ok:
            return (f"Bundle already complete at {paths['base']}",)
        _dl.download_bundle(bundle_dir)
        ok, missing, paths = check_bundle(bundle_dir)
        status = "complete" if ok else f"still missing: {missing}"
        return (f"Download {status} at {paths['base']}",)


class NAVAModelLoader:
    """Load the NAVA pipeline (backbone + VAEs + T5) with memory options."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bundle_dir": ("STRING", {"default": DEFAULT_MODEL_SUBDIR}),
                "modality": (["audio_video", "video", "audio"], {"default": "audio_video"}),
                "precision": (["bf16", "fp16"], {"default": "bf16"}),
                "t5_offload": ("BOOLEAN", {"default": True}),
                "block_swap": ("BOOLEAN", {"default": True}),
                "block_swap_group_size": ("INT", {"default": 1, "min": 1, "max": 30}),
            },
        }

    RETURN_TYPES = ("NAVA_PIPE",)
    RETURN_NAMES = ("nava_pipe",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, bundle_dir, modality, precision, t5_offload, block_swap, block_swap_group_size):
        wrapper = _loader.load_nava_pipeline(
            bundle_dir=bundle_dir,
            modality=modality,
            use_bf16=(precision == "bf16"),
            t5_offload=t5_offload,
            group_offload=block_swap,
            offload_group_size=block_swap_group_size,
        )
        return (wrapper,)


class NAVASpeakerReference:
    """Extract a ReDimNet speaker embedding from a reference voice for timbre control.

    Chain up to two of these into the sampler's ``spk_1`` / ``spk_2`` inputs; each
    binds (in order) to a ``<S>...<E>`` speech span in the prompt.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "nava_pipe": ("NAVA_PIPE",),
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("NAVA_SPK",)
    RETURN_NAMES = ("speaker",)
    FUNCTION = "extract"
    CATEGORY = CATEGORY

    def extract(self, nava_pipe, audio):
        emb = _spk.extract_speaker_embedding(nava_pipe, audio)
        return (emb,)


class NAVASampler:
    """Generate synchronized video + audio (or audio/video alone) from a prompt."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "nava_pipe": ("NAVA_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 512, "min": 128, "max": 1280, "step": 16}),
                "height": ("INT", {"default": 512, "min": 128, "max": 1280, "step": 16}),
                "frames": ("INT", {"default": 13, "min": 1, "max": 61, "tooltip": "Latent frames; pixel frames = (frames-1)*4+1"}),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
                "steps": ("INT", {"default": 50, "min": 1, "max": 200}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "video_guidance": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "audio_guidance": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "align_3d_cfg": ("BOOLEAN", {"default": True}),
                "video_align_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 15.0, "step": 0.1}),
                "audio_align_guidance": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 15.0, "step": 0.1}),
                "timbre_cfg": ("BOOLEAN", {"default": False}),
                "timbre_align_guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 15.0, "step": 0.1}),
                "vae_tiling": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "spk_1": ("NAVA_SPK",),
                "spk_2": ("NAVA_SPK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("frames", "audio")
    FUNCTION = "sample"
    CATEGORY = CATEGORY

    def sample(
        self,
        nava_pipe,
        prompt,
        width,
        height,
        frames,
        fps,
        steps,
        seed,
        video_guidance,
        audio_guidance,
        align_3d_cfg,
        video_align_guidance,
        audio_align_guidance,
        timbre_cfg,
        timbre_align_guidance,
        vae_tiling,
        first_frame=None,
        spk_1=None,
        spk_2=None,
    ):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        modality = nava_pipe.modality
        width, height = _round16(width), _round16(height)

        spk_embeds = [s for s in (spk_1, spk_2) if s is not None]

        batch, is_i2v = _inf.build_batch(
            nava_pipe,
            prompt=prompt,
            modality=modality,
            width=width,
            height=height,
            frames=frames,
            fps=fps,
            audio_tokens_per_sec=nava_pipe.cfg["data"]["audio_tokens_per_sec"],
            spatial_downsample=nava_pipe.cfg["spatial_downsample"],
            first_frame_image=first_frame,
            spk_embeds=spk_embeds if spk_embeds else None,
        )

        imgs, audio_list = _inf.run_sample(
            nava_pipe,
            batch,
            is_i2v,
            num_steps=steps,
            video_guidance_scale=video_guidance,
            audio_guidance_scale=audio_guidance,
            align_3d_cfg=align_3d_cfg,
            video_align_guidance_scale=video_align_guidance,
            audio_align_guidance_scale=audio_align_guidance,
            timbre_cfg=timbre_cfg and len(spk_embeds) > 0,
            timbre_align_guidance_scale=timbre_align_guidance,
            vae_tiling=vae_tiling,
        )

        image_out = _inf.video_to_comfy_image(imgs)
        if image_out is None:
            image_out = _placeholder_image()

        audio_out = _inf.audio_to_comfy_audio(audio_list)
        if audio_out is None:
            audio_out = _silent_audio()

        return (image_out, audio_out)


NODE_CLASS_MAPPINGS = {
    "NAVADownloadModels": NAVADownloadModels,
    "NAVAModelLoader": NAVAModelLoader,
    "NAVASpeakerReference": NAVASpeakerReference,
    "NAVASampler": NAVASampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NAVADownloadModels": "NAVA Download Models",
    "NAVAModelLoader": "NAVA Model Loader",
    "NAVASpeakerReference": "NAVA Speaker Reference",
    "NAVASampler": "NAVA Sampler",
}
