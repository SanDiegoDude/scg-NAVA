"""Extract ReDimNet speaker embeddings from a ComfyUI AUDIO input.

The upstream ``LocalAudioVAEAdapter.encode`` only accepts file paths; in ComfyUI
the reference voice arrives as an AUDIO dict, so we call the loaded ReDimNet
``spk_model`` directly on the waveform (matching the upstream code path).
"""

import torch
import torchaudio

SPK_SAMPLE_RATE = 16000
SPK_MAX_SECONDS = 30.0


@torch.no_grad()
def extract_speaker_embedding(pipe_wrapper, audio):
    """Return a ``[1, 192]`` speaker embedding tensor (CPU) or a zero fallback.

    ``audio`` is a ComfyUI AUDIO dict: ``{"waveform": [B, C, L], "sample_rate": int}``.
    """
    spk_model = getattr(pipe_wrapper.audio_vae, "spk_model", None)
    if spk_model is None:
        print("[scg-NAVA] ReDimNet speaker model unavailable; using zero embedding.")
        return torch.zeros((1, 192), dtype=torch.float32)

    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    if waveform.dim() == 3:
        waveform = waveform[0]  # [C, L]
    if sr != SPK_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=SPK_SAMPLE_RATE)

    spk_wav = waveform.mean(dim=0, keepdim=True)  # mono [1, L]
    max_len = int(SPK_MAX_SECONDS * SPK_SAMPLE_RATE)
    if spk_wav.shape[-1] > max_len:
        spk_wav = spk_wav[..., :max_len]

    device = pipe_wrapper.audio_vae.ltx_vae.device
    emb = spk_model(spk_wav.to(device)).cpu().float()
    return emb
