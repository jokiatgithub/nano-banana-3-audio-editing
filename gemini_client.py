#!/usr/bin/env python3
"""Minimal Google AI Studio (Gemini v1beta) client for TTS and Nano Banana 3 image editing.

Uses Python stdlib only. Loads GEMINI_API_KEY from local .env without printing it.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path


BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ENV = Path(__file__).resolve().parent / ".env"


def load_api_key(env_path: Path = DEFAULT_ENV) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError(f"GEMINI_API_KEY not found in env or {env_path}")


def api_request(path: str, payload: dict | None = None, timeout: int = 180) -> dict:
    key = load_api_key()
    url = f"{BASE_URL}{path}"
    headers = {"x-goog-api-key": key}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {err.code} on {path}: {body[:1200]}") from None


def list_models(filter_substr: str = "") -> list[dict]:
    models: list[dict] = []
    page_token = ""
    while True:
        q = "?pageSize=200" + (f"&pageToken={page_token}" if page_token else "")
        res = api_request(f"/models{q}")
        for m in res.get("models", []):
            name = m.get("name", "")
            disp = m.get("displayName", "")
            if not filter_substr or filter_substr.lower() in (name + " " + disp).lower():
                models.append({
                    "name": name,
                    "displayName": disp,
                    "methods": m.get("supportedGenerationMethods", []),
                })
        page_token = res.get("nextPageToken", "")
        if not page_token:
            break
    return models


def generate_tts(
    model: str,
    text: str,
    voice: str,
    out_wav: Path,
) -> dict:
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }
    res = api_request(f"/models/{model}:generateContent", payload, timeout=180)
    parts = res["candidates"][0]["content"]["parts"]
    audio_part = next((p["inlineData"] for p in parts if "inlineData" in p), None)
    if not audio_part:
        raise RuntimeError(f"No inlineData audio in response: {json.dumps(res)[:600]}")

    raw = base64.b64decode(audio_part["data"])
    mime = audio_part.get("mimeType", "")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Gemini TTS typically returns audio/L16;codec=pcm;rate=24000
    if "wav" in mime.lower():
        out_wav.write_bytes(raw)
        sr = None
    else:
        sr = 24000
        for tok in mime.split(";"):
            tok = tok.strip()
            if tok.startswith("rate="):
                sr = int(tok.split("=", 1)[1])
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(raw)

    return {
        "model": model,
        "voice": voice,
        "mimeType": mime,
        "bytes": len(raw),
        "sampleRate": sr,
        "outWav": str(out_wav),
    }


def edit_image(
    model: str,
    in_image: Path,
    prompt: str,
    out_image: Path,
    aspect_ratio: str | None = None,
    image_size: str | None = None,
) -> dict:
    b64 = base64.b64encode(in_image.read_bytes()).decode("ascii")
    mime = "image/png" if in_image.suffix.lower() == ".png" else "image/jpeg"
    gen_cfg: dict = {"responseModalities": ["IMAGE", "TEXT"]}
    img_cfg: dict = {}
    if aspect_ratio:
        img_cfg["aspectRatio"] = aspect_ratio
    if image_size:
        img_cfg["imageSize"] = image_size
    if img_cfg:
        gen_cfg["imageConfig"] = img_cfg

    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": mime, "data": b64}},
                ],
            }
        ],
        "generationConfig": gen_cfg,
    }
    res = api_request(f"/models/{model}:generateContent", payload, timeout=240)
    cand = res["candidates"][0]
    parts = cand.get("content", {}).get("parts", [])
    texts = [p["text"] for p in parts if "text" in p]
    img_part = next((p["inlineData"] for p in parts if "inlineData" in p), None)
    if not img_part:
        raise RuntimeError(
            f"No image returned (finishReason={cand.get('finishReason')}). Texts: {texts}"
        )
    out_bytes = base64.b64decode(img_part["data"])
    out_image.parent.mkdir(parents=True, exist_ok=True)
    out_image.write_bytes(out_bytes)
    return {
        "model": model,
        "inImage": str(in_image),
        "outImage": str(out_image),
        "mimeType": img_part.get("mimeType"),
        "bytes": len(out_bytes),
        "textNotes": texts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ls = sub.add_parser("models")
    p_ls.add_argument("--filter", default="")

    p_tts = sub.add_parser("tts")
    p_tts.add_argument("--model", required=True)
    p_tts.add_argument("--voice", default="Orus")
    p_tts.add_argument("--text", required=True)
    p_tts.add_argument("--out", required=True, type=Path)

    p_ed = sub.add_parser("edit")
    p_ed.add_argument("--model", required=True)
    p_ed.add_argument("--input", required=True, type=Path)
    p_ed.add_argument("--prompt", required=True)
    p_ed.add_argument("--out", required=True, type=Path)
    p_ed.add_argument("--aspect-ratio", default=None)
    p_ed.add_argument("--image-size", default=None)

    args = parser.parse_args()
    if args.cmd == "models":
        print(json.dumps(list_models(args.filter), indent=2))
    elif args.cmd == "tts":
        print(json.dumps(generate_tts(args.model, args.text, args.voice, args.out), indent=2))
    elif args.cmd == "edit":
        print(
            json.dumps(
                edit_image(
                    args.model,
                    args.input,
                    args.prompt,
                    args.out,
                    aspect_ratio=args.aspect_ratio,
                    image_size=args.image_size,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
