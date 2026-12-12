# -*- coding: utf-8 -*-
"""Decode prepared female and male 50-utterance sets using ONE trained CTC model.

From repository root:
    python3 05ctc/evaluate_speakers.py

Required:
    05ctc/exp_train_large/phone_model_ctc/best_model.pt
    05ctc/exp_train_large/eval_speakers/{female,male}/{feats.scp,label}
"""
from pathlib import Path
import sys
import json

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CTC_DIR = ROOT / "05ctc"
sys.path.insert(0, str(CTC_DIR))
from my_model import MyCTCModel

EXP = CTC_DIR / "exp_train_large"
MODEL_DIR = EXP / "phone_model_ctc"
EVAL_DIR = EXP / "eval_speakers"


def load_token_list(path):
    tokens = {0: "<blank>"}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 2:
            raise ValueError("Invalid token_list line: " + line)
        tokens[int(parts[1])] = parts[0]
    return tokens


def read_mean_std(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    mean = np.asarray(lines[1].split(), dtype=np.float32)
    std = np.asarray(lines[3].split(), dtype=np.float32)
    std = np.maximum(std, 1e-10)
    return mean, std


def ctc_greedy(token_indices, tokens):
    result = []
    previous = -1
    for index in token_indices:
        index = int(index)
        if index != previous and index != 0:
            result.append(tokens[index])
        previous = index
    return result


def read_records(feats_path, labels_path):
    if not feats_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            "Evaluation data is missing. Run: python3 05ctc/prepare_eval.py"
        )
    feats = {}
    for line in feats_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 4 or p[0] in feats:
            raise ValueError("Invalid or duplicate feature record: " + line)
        feats[p[0]] = (Path(p[1]), int(p[2]), int(p[3]))
    labels = {}
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) < 2 or p[0] in labels:
            raise ValueError("Invalid or duplicate label record: " + line)
        labels[p[0]] = [int(x) for x in p[1:]]
    if not feats or set(feats) != set(labels) or len(feats) != 50:
        raise ValueError("Expected exactly 50 matching feature/label records")
    return feats, labels


def decode_speaker(speaker, model, device, tokens, mean, std):
    feats, labels = read_records(
        EVAL_DIR / speaker / "feats.scp", EVAL_DIR / speaker / "label"
    )
    output = EVAL_DIR / speaker
    output.mkdir(parents=True, exist_ok=True)
    hypothesis_lines, reference_lines = [], []
    # One utterance at a time: no padding/sorting needed, and no accidental
    # decoding of padded frames.
    with torch.inference_mode():
        for utt_id in sorted(feats):
            path, frames, dims = feats[utt_id]
            if dims != len(mean):
                raise ValueError("Unexpected FBANK dimensionality: " + utt_id)
            array = np.fromfile(str(path), dtype=np.float32)
            if array.size != frames * dims:
                raise ValueError("FBANK file length mismatch: " + str(path))
            array = (array.reshape(frames, dims) - mean) / std
            x = torch.from_numpy(array[None, :, :].copy()).to(device)
            lengths = torch.tensor([frames], dtype=torch.long)
            logits, out_lengths = model(x, lengths)
            valid = int(out_lengths[0])
            if valid < 1:
                raise ValueError("Empty model output: " + utt_id)
            ids = logits[0, :valid, :].argmax(dim=-1).cpu().tolist()
            hypothesis = ctc_greedy(ids, tokens)
            reference = [tokens[idx] for idx in labels[utt_id]]
            hypothesis_lines.append(utt_id + " " + " ".join(hypothesis))
            reference_lines.append(utt_id + " " + " ".join(reference))
    (output / "hypothesis.txt").write_text(
        "\n".join(hypothesis_lines) + "\n", encoding="utf-8"
    )
    (output / "reference.txt").write_text(
        "\n".join(reference_lines) + "\n", encoding="utf-8"
    )
    print(speaker + ": decoded 50 utterances -> " + str(output))


def main():
    config_path = MODEL_DIR / "config.json"
    model_path = MODEL_DIR / "best_model.pt"
    for path in (config_path, model_path, MODEL_DIR / "mean_std.txt", EXP / "data/phone/token_list"):
        if not path.is_file():
            raise FileNotFoundError("Missing " + str(path) + ". Train CTC first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    mean, std = read_mean_std(MODEL_DIR / "mean_std.txt")
    tokens = load_token_list(EXP / "data/phone/token_list")

    model = MyCTCModel(
        dim_in=len(mean),
        dim_enc_hid=config["hidden_dim"],
        dim_enc_proj=config["projection_dim"],
        dim_out=len(tokens),
        enc_num_layers=config["num_layers"],
        enc_bidirectional=config["bidirectional"],
        enc_sub_sample=config["sub_sample"],
        enc_rnn_type=config["rnn_type"],
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load state_dict weights only; supports old and new PyTorch versions.
    try:
        state = torch.load(str(model_path), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(model_path), map_location="cpu")
    model.load_state_dict(state)
    model.to(device).eval()
    print("Model:", model_path, "| device:", device)
    for speaker in ("female", "male"):
        decode_speaker(speaker, model, device, tokens, mean, std)
    print("Next: python3 05ctc/compare_results.py")


if __name__ == "__main__":
    main()
