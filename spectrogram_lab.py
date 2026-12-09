#!/usr/bin/env python3
"""FFT spectrogram <-> audio lab for image-model audio editing experiments.

Pure NumPy + Pillow + stdlib wave implementation so it runs fast with zero extra deps.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


DEFAULT_SR = 16000
DEFAULT_N_FFT = 1024
DEFAULT_HOP = 128
DEFAULT_DB_MIN = -65.0
DEFAULT_DB_MAX = 0.0


def load_wav_mono(path: Path, target_sr: int = DEFAULT_SR) -> np.ndarray:
    """Decode any audio file via ffmpeg into float32 mono PCM at target_sr."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "-f",
        "f32le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise ValueError(f"Decoded empty audio from {path}")
    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = audio / peak * 0.92
    return audio


def save_wav_mono(path: Path, audio: np.ndarray, sr: int = DEFAULT_SR) -> None:
    """Save float32 mono audio in [-1, 1] as 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.98:
        audio = audio / peak * 0.95
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def hann_window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float64)


def stft(audio: np.ndarray, n_fft: int = DEFAULT_N_FFT, hop: int = DEFAULT_HOP) -> np.ndarray:
    """Centered STFT returning complex array shape (n_fft // 2 + 1, n_frames)."""
    pad = n_fft // 2
    y = np.pad(audio.astype(np.float64), (pad, pad), mode="reflect")
    win = hann_window(n_fft)
    n_frames = 1 + (len(y) - n_fft) // hop
    if n_frames <= 0:
        raise ValueError("Audio too short for STFT")
    indices = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[indices] * win[None, :]
    spec = np.fft.rfft(frames, axis=1).T
    return spec


def istft(
    spec: np.ndarray,
    hop: int = DEFAULT_HOP,
    length: int | None = None,
) -> np.ndarray:
    """Inverse centered STFT matching stft()."""
    n_fft = (spec.shape[0] - 1) * 2
    n_frames = spec.shape[1]
    win = hann_window(n_fft)
    win_sq = win * win
    expected_len = n_fft + hop * (n_frames - 1)
    y = np.zeros(expected_len, dtype=np.float64)
    wsum = np.zeros(expected_len, dtype=np.float64)

    frames = np.fft.irfft(spec.T, n=n_fft, axis=1) * win[None, :]
    for i in range(n_frames):
        start = i * hop
        y[start : start + n_fft] += frames[i]
        wsum[start : start + n_fft] += win_sq

    mask = wsum > 1e-8
    y[mask] /= wsum[mask]

    pad = n_fft // 2
    y = y[pad : expected_len - pad]
    if length is not None:
        if len(y) > length:
            y = y[:length]
        elif len(y) < length:
            y = np.pad(y, (0, length - len(y)))
    return y.astype(np.float32)


def fast_griffin_lim(
    mag: np.ndarray,
    hop: int = DEFAULT_HOP,
    n_iter: int = 120,
    momentum: float = 0.99,
    length: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Perraudin et al. Fast Griffin-Lim phase reconstruction from magnitude spectrogram."""
    rng = np.random.default_rng(seed)
    angles = np.exp(2j * np.pi * rng.random(mag.shape))
    spec = mag * angles
    prev_rebuilt = spec.copy()
    n_fft = (mag.shape[0] - 1) * 2

    for _ in range(n_iter):
        audio = istft(spec, hop=hop, length=length)
        rebuilt = stft(audio, n_fft=n_fft, hop=hop)
        if rebuilt.shape[1] != mag.shape[1]:
            if rebuilt.shape[1] > mag.shape[1]:
                rebuilt = rebuilt[:, : mag.shape[1]]
            else:
                rebuilt = np.pad(rebuilt, ((0, 0), (0, mag.shape[1] - rebuilt.shape[1])))
        t = rebuilt + momentum * (rebuilt - prev_rebuilt)
        phase = t / np.maximum(np.abs(t), 1e-12)
        spec = mag * phase
        prev_rebuilt = rebuilt

    return istft(spec, hop=hop, length=length)


def pad_to_standard_ratio(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    hop: int = DEFAULT_HOP,
    target_width: int | None = None,
) -> np.ndarray:
    """Pad audio slightly with silence so STFT width hits a clean 3:2 or 16:9 ratio."""
    cur_frames = 1 + len(audio) // hop
    if target_width is None:
        # Height is 512 bins. Clean standard widths: 768 (3:2), 910 (16:9), 1024 (2:1).
        candidates = [768, 910, 1024]
        target_width = next((w for w in candidates if w >= cur_frames + 12), cur_frames + 12)
    target_samples = (target_width - 1) * hop
    if len(audio) >= target_samples:
        return audio[:target_samples]
    deficit = target_samples - len(audio)
    left = min(deficit // 3, int(0.18 * sr))
    right = deficit - left
    return np.pad(audio, (left, right), mode="constant")


def add_white_noise(audio: np.ndarray, snr_db: float = 4.0, seed: int = 7) -> np.ndarray:
    """Mix broadband Gaussian white noise at a target SNR (dB) over active speech."""
    rng = np.random.default_rng(seed)
    active = audio[np.abs(audio) > 0.02]
    sig_power = float(np.mean(active * active)) if active.size > 0 else float(np.mean(audio * audio))
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=audio.shape).astype(np.float32)
    mixed = audio + noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.95:
        mixed = mixed / peak * 0.92
    return mixed


def audio_to_spectrogram_image(
    audio: np.ndarray,
    out_png: Path,
    meta_json: Path,
    sr: int = DEFAULT_SR,
    n_fft: int = DEFAULT_N_FFT,
    hop: int = DEFAULT_HOP,
    db_min: float = DEFAULT_DB_MIN,
    db_max: float = DEFAULT_DB_MAX,
    ref_max: float | None = None,
) -> dict:
    spec = stft(audio, n_fft=n_fft, hop=hop)
    mag = np.abs(spec)
    # Drop the single Nyquist bin (index 512) so height is exactly 512 px.
    mag_vis = mag[:-1, :]
    ref = float(ref_max) if ref_max is not None else float(np.max(mag_vis))
    ref = max(ref, 1e-8)

    db = 20.0 * np.log10(np.maximum(mag_vis / ref, 1e-6))
    norm = np.clip((db - db_min) / (db_max - db_min), 0.0, 1.0)
    img_arr = np.flipud((norm * 255.0).round().astype(np.uint8))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_arr, mode="L").save(out_png)

    meta = {
        "sr": sr,
        "n_fft": n_fft,
        "hop": hop,
        "db_min": db_min,
        "db_max": db_max,
        "ref_max": ref,
        "width": int(img_arr.shape[1]),
        "height": int(img_arr.shape[0]),
        "num_samples": int(len(audio)),
        "duration_sec": round(len(audio) / sr, 4),
    }
    meta_json.write_text(json.dumps(meta, indent=2))
    return meta


def spectrogram_image_to_audio(
    in_png: Path,
    meta_json: Path,
    out_wav: Path,
    n_iter: int = 120,
    floor_px: int = 0,
) -> dict:
    meta = json.loads(meta_json.read_text())
    width = int(meta["width"])
    height = int(meta["height"])
    sr = int(meta["sr"])
    hop = int(meta["hop"])
    db_min = float(meta["db_min"])
    db_max = float(meta["db_max"])
    ref_max = float(meta["ref_max"])
    num_samples = int(meta["num_samples"])

    img = Image.open(in_png).convert("L")
    orig_size = img.size
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    arr = np.asarray(img, dtype=np.float64)
    if floor_px > 0:
        arr = np.where(arr <= floor_px, 0.0, arr)

    norm = np.flipud(arr) / 255.0
    db = norm * (db_max - db_min) + db_min
    mag_vis = np.where(norm <= 0.0, 0.0, ref_max * (10.0 ** (db / 20.0)))
    # Re-append zero Nyquist bin
    mag = np.vstack([mag_vis, np.zeros((1, width), dtype=np.float64)])

    audio = fast_griffin_lim(mag, hop=hop, n_iter=n_iter, length=num_samples)
    save_wav_mono(out_wav, audio, sr=sr)
    return {
        "input_png": str(in_png),
        "input_size": list(orig_size),
        "resized_to": [width, height],
        "output_wav": str(out_wav),
        "duration_sec": round(len(audio) / sr, 4),
        "rms": round(float(np.sqrt(np.mean(audio * audio))), 5),
        "p5_px": float(np.percentile(arr, 5)),
        "p50_px": float(np.percentile(arr, 50)),
        "p99_px": float(np.percentile(arr, 99)),
    }


def draw_word_box(
    in_png: Path,
    meta_json: Path,
    out_png: Path,
    start_sec: float,
    end_sec: float,
    freq_min_hz: float = 0.0,
    freq_max_hz: float = 7800.0,
    color: str = "#B026FF",
    stroke: int = 4,
) -> dict:
    meta = json.loads(meta_json.read_text())
    width = int(meta["width"])
    height = int(meta["height"])
    dur = float(meta["duration_sec"])
    nyquist = float(meta["sr"]) / 2.0

    img = Image.open(in_png).convert("RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.LANCZOS)

    x0 = max(0, min(width - 1, int(round((start_sec / dur) * width))))
    x1 = max(x0 + 2, min(width - 1, int(round((end_sec / dur) * width))))
    y_bottom = max(0, min(height - 1, height - 1 - int(round((freq_min_hz / nyquist) * (height - 1)))))
    y_top = max(0, min(height - 1, height - 1 - int(round((freq_max_hz / nyquist) * (height - 1)))))

    draw = ImageDraw.Draw(img)
    draw.rectangle([x0, y_top, x1, y_bottom], outline=color, width=stroke)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {"box_px": [x0, y_top, x1, y_bottom], "start_sec": start_sec, "end_sec": end_sec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectrogram audio editing lab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Normalize, pad, add noise, and export clean+noisy specs")
    p_prep.add_argument("--input", required=True, type=Path)
    p_prep.add_argument("--out-dir", required=True, type=Path)
    p_prep.add_argument("--snr-db", type=float, default=4.5)
    p_prep.add_argument("--target-width", type=int, default=None)

    p_enc = sub.add_parser("encode", help="Audio -> spectrogram PNG")
    p_enc.add_argument("--input", required=True, type=Path)
    p_enc.add_argument("--out-png", required=True, type=Path)
    p_enc.add_argument("--meta", required=True, type=Path)
    p_enc.add_argument("--ref-meta", type=Path, default=None)

    p_dec = sub.add_parser("decode", help="Spectrogram PNG -> audio WAV via Fast Griffin-Lim")
    p_dec.add_argument("--input", required=True, type=Path)
    p_dec.add_argument("--meta", required=True, type=Path)
    p_dec.add_argument("--out-wav", required=True, type=Path)
    p_dec.add_argument("--iters", type=int, default=120)
    p_dec.add_argument("--floor-px", type=int, default=0)

    p_box = sub.add_parser("box", help="Draw purple bounding box over a word interval")
    p_box.add_argument("--input", required=True, type=Path)
    p_box.add_argument("--meta", required=True, type=Path)
    p_box.add_argument("--out-png", required=True, type=Path)
    p_box.add_argument("--start", required=True, type=float)
    p_box.add_argument("--end", required=True, type=float)
    p_box.add_argument("--freq-max", type=float, default=7800.0)

    args = parser.parse_args()

    if args.cmd == "prepare":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        clean = load_wav_mono(args.input, DEFAULT_SR)
        clean = pad_to_standard_ratio(clean, DEFAULT_SR, DEFAULT_HOP, args.target_width)
        noisy = add_white_noise(clean, snr_db=args.snr_db)

        clean_wav = args.out_dir / "01_clean.wav"
        noisy_wav = args.out_dir / "02_noisy.wav"
        save_wav_mono(clean_wav, clean, DEFAULT_SR)
        save_wav_mono(noisy_wav, noisy, DEFAULT_SR)

        meta_path = args.out_dir / "meta.json"
        # Compute ref_max from noisy signal so both clean and noisy share exact dB scale.
        noisy_meta = audio_to_spectrogram_image(
            noisy,
            args.out_dir / "02_noisy_spec.png",
            meta_path,
        )
        audio_to_spectrogram_image(
            clean,
            args.out_dir / "01_clean_spec.png",
            args.out_dir / "clean_meta.json",
            ref_max=noisy_meta["ref_max"],
        )
        # Also verify clean roundtrip immediately
        rt_info = spectrogram_image_to_audio(
            args.out_dir / "01_clean_spec.png",
            meta_path,
            args.out_dir / "01_clean_roundtrip.wav",
        )
        print(json.dumps({"meta": noisy_meta, "clean_roundtrip": rt_info}, indent=2))

    elif args.cmd == "encode":
        ref_max = None
        if args.ref_meta:
            ref_max = json.loads(args.ref_meta.read_text())["ref_max"]
        audio = load_wav_mono(args.input, DEFAULT_SR)
        meta = audio_to_spectrogram_image(audio, args.out_png, args.meta, ref_max=ref_max)
        print(json.dumps(meta, indent=2))

    elif args.cmd == "decode":
        info = spectrogram_image_to_audio(
            args.input,
            args.meta,
            args.out_wav,
            n_iter=args.iters,
            floor_px=args.floor_px,
        )
        print(json.dumps(info, indent=2))

    elif args.cmd == "box":
        info = draw_word_box(
            args.input,
            args.meta,
            args.out_png,
            start_sec=args.start,
            end_sec=args.end,
            freq_max_hz=args.freq_max,
        )
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
