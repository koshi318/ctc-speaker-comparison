# -*- coding: utf-8 -*-
"""JSUT basic5000 を SoX なしで 16 kHz / 16-bit PCM WAV に変換する。"""
from pathlib import Path
import math
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

root = Path(__file__).resolve().parent.parent
input_dir = root / "data/original/jsut_ver1.1/basic5000/wav"
output_dir = root / "data/wav"
list_dir = root / "data/label/all"
output_dir.mkdir(parents=True, exist_ok=True)
list_dir.mkdir(parents=True, exist_ok=True)

if not input_dir.is_dir():
    raise SystemExit(f"音声データが見つかりません: {input_dir}")

with (list_dir / "wav.scp").open("w", encoding="utf-8") as scp:
    for n in range(1, 5001):
        name = f"BASIC5000_{n:04d}"
        src = input_dir / f"{name}.wav"
        dst = output_dir / f"{name}.wav"
        if not src.is_file():
            raise SystemExit(f"音声ファイルが見つかりません: {src}")
        sr, audio = wavfile.read(src)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            g = math.gcd(sr, 16000)
            audio = resample_poly(audio.astype(np.float64), 16000 // g, sr // g)
        audio = np.clip(np.rint(audio), -32768, 32767).astype(np.int16)
        wavfile.write(dst, 16000, audio)
        scp.write(f"{name} {dst.resolve()}\n")
        if n % 500 == 0:
            print(f"{n}/5000 発話を変換しました", flush=True)
print("音声変換が完了しました")
