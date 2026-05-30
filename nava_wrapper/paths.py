"""Filesystem layout helpers for the NAVA weight bundle.

The upstream loader (``nava_src``) hard-codes a number of relative sub-paths
inside the checkpoint directory, e.g. ``Wan2.2-TI2V-5B/Wan2.2_VAE.pth`` and
``params/LTX2/ltx-2.3-22b-dev_audio_vae.safetensors``. We download the full
HuggingFace repo into one directory and point every component at it, so the
expected layout is::

    <models>/NAVA/
        NAVA.safetensors
        config.json
        nava.yaml
        Wan2.2-TI2V-5B/
            Wan2.2_VAE.pth
            models_t5_umt5-xxl-enc-bf16.pth
            google/umt5-xxl/{spiece.model,tokenizer.json}
        params/
            LTX2/ltx-2.3-22b-dev_audio_vae.safetensors
"""

import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)  # the scg-NAVA custom-node directory

# Absolute path to the vendored upstream backbone config.
JOINT_CONFIG_PATH = os.path.join(
    PACKAGE_ROOT,
    "nava_src",
    "models",
    "nava",
    "configs",
    "model",
    "dit",
    "NAVA_6B.json",
)

# Default sub-directory (under ComfyUI/models) that holds the weight bundle.
DEFAULT_MODEL_SUBDIR = "NAVA"

# File / sub-path names inside the bundle.
BACKBONE_FILENAME = "NAVA.safetensors"
WAN_SUBDIR = "Wan2.2-TI2V-5B"
WAN_VAE_FILENAME = "Wan2.2_VAE.pth"
T5_FILENAME = "models_t5_umt5-xxl-enc-bf16.pth"
T5_TOKENIZER_SUBDIR = os.path.join("google", "umt5-xxl")
AUDIO_VAE_SUBDIR = "params"  # init_ltx_vae looks for "<this>/LTX2/...safetensors"
AUDIO_VAE_RELPATH = os.path.join("LTX2", "ltx-2.3-22b-dev_audio_vae.safetensors")


def get_models_root():
    """Return ``ComfyUI/models`` (falling back to a sibling guess off-tree)."""
    try:
        import folder_paths

        return folder_paths.models_dir
    except Exception:
        # custom_nodes/<pkg> -> ComfyUI/models
        comfy_root = os.path.dirname(os.path.dirname(PACKAGE_ROOT))
        return os.path.join(comfy_root, "models")


def resolve_bundle_dir(bundle_dir=None):
    """Resolve the weight-bundle directory.

    ``bundle_dir`` may be absolute, or relative to ``ComfyUI/models``. When not
    given, defaults to ``ComfyUI/models/NAVA``.
    """
    if bundle_dir and os.path.isabs(bundle_dir):
        return bundle_dir
    root = get_models_root()
    return os.path.join(root, bundle_dir or DEFAULT_MODEL_SUBDIR)


def bundle_paths(bundle_dir=None):
    """Return a dict of every absolute path the loader needs."""
    base = resolve_bundle_dir(bundle_dir)
    return {
        "base": base,
        "backbone": os.path.join(base, BACKBONE_FILENAME),
        "ckpt_dir": base,  # init_wan_vae_2_2 / T5 read "<ckpt_dir>/Wan2.2-TI2V-5B/..."
        "audio_vae_ckpt_dir": os.path.join(base, AUDIO_VAE_SUBDIR),
        "wan_vae": os.path.join(base, WAN_SUBDIR, WAN_VAE_FILENAME),
        "t5": os.path.join(base, WAN_SUBDIR, T5_FILENAME),
        "t5_tokenizer": os.path.join(base, WAN_SUBDIR, T5_TOKENIZER_SUBDIR),
        "audio_vae": os.path.join(base, AUDIO_VAE_SUBDIR, AUDIO_VAE_RELPATH),
    }


def check_bundle(bundle_dir=None):
    """Return ``(ok, missing_list, paths)`` describing bundle completeness."""
    paths = bundle_paths(bundle_dir)
    required = ["backbone", "wan_vae", "t5", "audio_vae"]
    missing = [k for k in required if not os.path.exists(paths[k])]
    return (len(missing) == 0, missing, paths)
