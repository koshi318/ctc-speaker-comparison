# -*- coding: utf-8 -*-
"""Calculate phone error rates (PER) for the two 50-utterance test sets.

Run from repository root:
    python3 05ctc/compare_results.py
"""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parents[1]
CTC_DIR = ROOT / "05ctc"
sys.path.insert(0, str(CTC_DIR))
import levenshtein

OUTPUT_DIR = CTC_DIR / "exp_train_large" / "eval_speakers"


def parse_file(path):
    if not path.is_file():
        raise FileNotFoundError("Missing " + str(path) + "; run evaluate_speakers.py first")
    items = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] in items:
            raise ValueError("Duplicate utterance ID in " + str(path) + ": " + p[0])
        items[p[0]] = p[1:]
    return items


def score_speaker(speaker):
    folder = OUTPUT_DIR / speaker
    hypotheses = parse_file(folder / "hypothesis.txt")
    references = parse_file(folder / "reference.txt")
    if len(hypotheses) != 50 or set(hypotheses) != set(references):
        raise ValueError(speaker + ": 50 matching hypothesis/reference items required")

    counts = {"S": 0, "D": 0, "I": 0, "N": 0}
    details = []
    for utt_id in sorted(references):
        hyp, ref = hypotheses[utt_id], references[utt_id]
        err, sub, dele, ins, ref_length = levenshtein.calculate_error(hyp, ref)
        counts["S"] += sub
        counts["D"] += dele
        counts["I"] += ins
        counts["N"] += ref_length
        details.append((utt_id, err, sub, dele, ins, ref_length, " ".join(ref), " ".join(hyp)))

    if counts["N"] == 0:
        raise ValueError(speaker + ": no reference phonemes")
    counts["PER"] = 100.0 * (counts["S"] + counts["D"] + counts["I"]) / counts["N"]

    with (folder / "utterance_results.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["utterance_id", "errors", "substitutions", "deletions",
                         "insertions", "reference_phones", "reference", "hypothesis"])
        writer.writerows(details)
    with (folder / "result.txt").open("w", encoding="utf-8") as out:
        out.write("Utterances: 50\n")
        out.write("Reference phonemes (N): %d\n" % counts["N"])
        out.write("Substitutions (S): %d\n" % counts["S"])
        out.write("Deletions (D): %d\n" % counts["D"])
        out.write("Insertions (I): %d\n" % counts["I"])
        out.write("PER: %.2f%%\n" % counts["PER"])
    return counts


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in ("female", "male"):
        c = score_speaker(speaker)
        rows.append([speaker, 50, c["N"], c["S"], c["D"], c["I"], "%.4f" % c["PER"]])
        print("%s: PER=%.2f%%, S=%d, D=%d, I=%d, N=%d" % (
            speaker, c["PER"], c["S"], c["D"], c["I"], c["N"]
        ))
    destination = OUTPUT_DIR / "comparison.csv"
    with destination.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["speaker", "utterances", "reference_phones", "S", "D", "I", "PER_percent"])
        writer.writerows(rows)
    print("Saved comparison: " + str(destination))
    print("Note: same trained female speaker vs a new male speaker; do not attribute any PER gap solely to sex.")


if __name__ == "__main__":
    main()
