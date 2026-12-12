# -*- coding: utf-8 -*-
"""Prepare 50 female JSUT and 50 self-recorded male utterances for CTC evaluation.

Run from repository root:
    python3 05ctc/prepare_eval.py

Male files: data/male_recordings/MALE_0001.wav ... MALE_0050.wav
Requirements: mono, uncompressed 16-bit PCM WAV, 16kHz, 44.1kHz or 48kHz.
"""
from pathlib import Path
import sys
import wave
from math import gcd

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "05ctc" / "exp_train_large"
OUT = EXP / "eval_speakers"
MALE_RAW = ROOT / "data" / "male_recordings"
N = 50

sys.path.insert(0, str(ROOT / "01compute_features"))
from importlib import import_module

# The original module name begins with a number, so import it via importlib.
FeatureExtractor = import_module("01_compute_fbank").FeatureExtractor


def read_mapping(path):
    if not path.is_file():
        raise FileNotFoundError("Required file is missing: " + str(path))
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts:
            if parts[0] in result:
                raise ValueError("Duplicate utterance ID: " + parts[0])
            result[parts[0]] = parts[1:]
    return result


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def load_male_wav(source, destination):
    if not source.is_file():
        raise FileNotFoundError("Missing recording: " + str(source))
    with wave.open(str(source), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        frames = wav.getnframes()
        compression = wav.getcomptype()
        raw = wav.readframes(frames)
    if channels != 1 or width != 2 or compression != "NONE":
        raise ValueError(
            str(source) + ": export mono, uncompressed, 16-bit PCM WAV"
        )
    if rate not in (16000, 44100, 48000):
        raise ValueError(str(source) + ": expected 16000, 44100 or 48000 Hz; got " + str(rate))
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    if len(samples) < int(rate * .05):
        raise ValueError(str(source) + ": recording is too short")
    if rate != 16000:
        common = gcd(rate, 16000)
        samples = resample_poly(samples, 16000 // common, rate // common)
    samples = np.clip(np.rint(samples), -32768, 32767).astype("<i2")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(destination), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(samples.tobytes())
    return samples


def main():
    female_features = read_mapping(ROOT / "01compute_features/fbank/test/feats.scp")
    female_labels = read_mapping(EXP / "data/phone/label_test")
    male_files = [MALE_RAW / ("MALE_%04d.wav" % n) for n in range(1, N + 1)]
    missing = [str(p) for p in male_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Put all 50 recordings on the lab PC under data/male_recordings. "
            "Missing examples: " + ", ".join(missing[:5])
        )

    female_feat_lines, female_label_lines = [], []
    male_feat_lines, male_label_lines = [], []

    extractor = FeatureExtractor(
        sample_frequency=16000, frame_length=25, frame_shift=10,
        num_mel_bins=40, low_frequency=20, high_frequency=8000, dither=1.0
    )
    np.random.seed(0)

    for index in range(1, N + 1):
        female_id = "BASIC5000_%04d" % index
        male_id = "MALE_%04d" % index
        if female_id not in female_features or female_id not in female_labels:
            raise KeyError("Female JSUT test item unavailable: " + female_id)
        if not female_labels[female_id]:
            raise ValueError("Empty reference for " + female_id)

        feature_fields = female_features[female_id]
        if len(feature_fields) < 3:
            raise ValueError("Bad feats.scp record for " + female_id)
        feature_path = Path(feature_fields[0]).resolve()
        if not feature_path.is_file():
            raise FileNotFoundError("Female feature file missing: " + str(feature_path))
        female_feat_lines.append(" ".join([female_id, str(feature_path)] + feature_fields[1:]))
        female_label_lines.append(" ".join([female_id] + female_labels[female_id]))

        samples = load_male_wav(
            male_files[index - 1], OUT / "male/wav16k" / (male_id + ".wav")
        )
        fbank, _ = extractor.ComputeFBANK(samples)
        if fbank.ndim != 2 or fbank.shape[0] < 1 or fbank.shape[1] != 40:
            raise ValueError("Invalid FBANK output for " + male_id)
        feature_path = (OUT / "male/features" / (male_id + ".bin")).resolve()
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        fbank.astype(np.float32).tofile(str(feature_path))
        male_feat_lines.append("%s %s %d %d" % (
            male_id, feature_path, fbank.shape[0], fbank.shape[1]
        ))
        # Same sentence as the female recording -> same reference phoneme IDs.
        male_label_lines.append(" ".join([male_id] + female_labels[female_id]))

    for speaker, feat_lines, label_lines in (
        ("female", female_feat_lines, female_label_lines),
        ("male", male_feat_lines, male_label_lines),
    ):
        write_lines(OUT / speaker / "feats.scp", feat_lines)
        write_lines(OUT / speaker / "label", label_lines)
        print(speaker + ": prepared " + str(len(feat_lines)) + " utterances")
    print("Ready for: python3 05ctc/evaluate_speakers.py")


if __name__ == "__main__":
    main()
