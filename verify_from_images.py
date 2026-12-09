#!/usr/bin/env python3
"""Independent verification script.

Takes ONLY the raw Nano Banana 3 output images + meta.json FFT constants,
checks SHA-256 integrity, and deterministically reconstructs every WAV file
using pure NumPy Fast Griffin-Lim (zero audio models, zero post-processing).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from spectrogram_lab import load_wav_mono, spectrogram_image_to_audio, stft


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rms_db(x: np.ndarray) -> float:
    return round(20.0 * math.log10(max(float(np.sqrt(np.mean(x * x))), 1e-9)), 2)


def main() -> None:
    root = Path(__file__).resolve().parent
    art = root / "artifacts"
    out = root / "rebuilt_verification"
    out.mkdir(exist_ok=True)

    manifest = json.loads((root / "manifest.json").read_text())
    print("1) Verifying SHA-256 checksums of raw artifacts...")
    for rel, expected in manifest["files"].items():
        actual = sha256(root / rel)
        assert actual == expected["sha256"], f"Checksum mismatch for {rel}"
    print(f"   OK: all {len(manifest['files'])} files match SHA-256 manifest.")

    print("2) Reconstructing audio purely from Nano Banana 3 spectrogram images...")
    meta = art / "meta.json"
    jobs = [
        ("02_noisy_spec.png", "02_rebuilt_noisy.wav"),
        ("03_denoised_spec.jpg", "03_rebuilt_denoised.wav"),
        ("04_birds_spec.jpg", "04_rebuilt_birds.wav"),
        ("05_deleted_not_spec.jpg", "05_rebuilt_deleted_not.wav"),
    ]
    sr = 16000
    for img_name, wav_name in jobs:
        info = spectrogram_image_to_audio(art / img_name, meta, out / wav_name, n_iter=120, floor_px=0)
        y = load_wav_mono(out / wav_name, sr)
        gap = y[int(1.25 * sr) : int(1.65 * sr)]
        S = np.abs(stft(y))
        hf = float(np.mean(S[224:480, :] ** 2) / max(np.mean(S**2), 1e-12))
        print(
            f"   {img_name:24s} -> {wav_name:28s} | rms={rms_db(y):6.2f} dB | "
            f"gap={rms_db(gap):6.2f} dB | hf_ratio={hf:.5f}"
        )

    print("3) Done! Listen to rebuilt_verification/*.wav and compare with artifacts/*.wav.")


if __name__ == "__main__":
    main()
