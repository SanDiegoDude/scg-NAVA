"""HuggingFace download helper for the NAVA weight bundle (~40 GB)."""

import os

from .paths import resolve_bundle_dir, check_bundle

REPO_ID = "ernie-research/NAVA"

# Everything the inference pipeline needs. We deliberately skip the assets/ and
# README to keep the bundle lean.
ALLOW_PATTERNS = [
    "NAVA.safetensors",
    "config.json",
    "nava.yaml",
    "example_prompts.jsonl",
    "Wan2.2-TI2V-5B/*",
    "Wan2.2-TI2V-5B/google/umt5-xxl/*",
    "params/LTX2/*",
]


def download_bundle(bundle_dir=None, verbose=True):
    """Download (or resume) the NAVA bundle into the resolved directory.

    Returns the absolute bundle path. Safe to re-run; HF skips complete files.
    """
    target = resolve_bundle_dir(bundle_dir)
    os.makedirs(target, exist_ok=True)
    if verbose:
        print(f"[scg-NAVA] Downloading {REPO_ID} -> {target}")

    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=target,
        allow_patterns=ALLOW_PATTERNS,
    )
    ok, missing, _ = check_bundle(bundle_dir)
    if not ok:
        raise RuntimeError(f"Download finished but bundle still missing: {missing}")
    if verbose:
        print(f"[scg-NAVA] Bundle ready at {path}")
    return path
