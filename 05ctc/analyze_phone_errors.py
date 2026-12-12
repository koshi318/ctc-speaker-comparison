# -*- coding: utf-8 -*-
"""Analyze phoneme errors for female and male test utterances.

Run from repository root:
    python 05ctc/analyze_phone_errors.py

Uses already saved reference.txt and hypothesis.txt. No model training needed.
"""
from collections import Counter
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "05ctc" / "exp_train_large" / "eval_speakers"


def load_sequences(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing: {path}")
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            if fields[0] in result:
                raise ValueError(f"Duplicate utterance: {fields[0]}")
            result[fields[0]] = fields[1:]
    return result


def alignment(reference, hypothesis):
    """Minimum edit distance. Prefer match/substitute, deletion, insertion on ties.

    Returns operations (operation, reference_phone, recognized_phone).
    Empty phoneme is represented by '' for insertion/deletion.
    """
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "D"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            matched = reference[i - 1] == hypothesis[j - 1]
            diag = dp[i - 1][j - 1] + (0 if matched else 1)
            deletion = dp[i - 1][j] + 1
            insertion = dp[i][j - 1] + 1
            best = min(diag, deletion, insertion)
            dp[i][j] = best
            back[i][j] = ("M" if matched else "S") if diag == best else ("D" if deletion == best else "I")
    i, j = n, m
    result = []
    while i > 0 or j > 0:
        operation = back[i][j]
        if operation in ("M", "S"):
            result.append((operation, reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif operation == "D":
            result.append((operation, reference[i - 1], ""))
            i -= 1
        else:
            result.append((operation, "", hypothesis[j - 1]))
            j -= 1
    result.reverse()
    return result


def save_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def analyze(speaker):
    folder = BASE / speaker
    references = load_sequences(folder / "reference.txt")
    hypotheses = load_sequences(folder / "hypothesis.txt")
    if set(references) != set(hypotheses):
        raise ValueError(f"{speaker}: reference/hypothesis IDs do not match")
    confusion = Counter()
    reference_counts = Counter()
    substitution_counts = Counter()
    deletion_counts = Counter()
    insertion_counts = Counter()
    utterance_rows = []
    alignment_rows = []
    for identifier in sorted(references):
        ref = references[identifier]
        hyp = hypotheses[identifier]
        ops = alignment(ref, hyp)
        errors = Counter(op for op, _, _ in ops)
        for position, (op, source, target) in enumerate(ops, start=1):
            alignment_rows.append([identifier, position, op, source, target])
            if source:
                reference_counts[source] += 1
            if op == "S":
                confusion[(source, target)] += 1
                substitution_counts[source] += 1
            elif op == "D":
                deletion_counts[source] += 1
            elif op == "I":
                insertion_counts[target] += 1
        s, d, ins = errors["S"], errors["D"], errors["I"]
        utterance_rows.append([
            identifier, len(ref), s, d, ins, s + d + ins,
            round(100 * (s + d + ins) / len(ref), 2) if ref else "",
            " ".join(ref), " ".join(hyp)
        ])

    save_csv(folder / "phone_alignment.csv",
             ["utterance_id", "position", "operation", "reference_phone", "hypothesis_phone"],
             alignment_rows)
    save_csv(folder / "phone_substitutions.csv",
             ["reference_phone", "recognized_as", "count"],
             [(a, b, c) for (a, b), c in sorted(confusion.items(), key=lambda x: (-x[1], x[0]))])
    save_csv(folder / "phone_statistics.csv",
             ["phone", "reference_occurrences", "substitutions", "deletions", "insertions_as_prediction",
              "reference_error_count", "reference_error_percent"],
             [[p, reference_counts[p], substitution_counts[p], deletion_counts[p], insertion_counts[p],
               substitution_counts[p] + deletion_counts[p],
               round(100 * (substitution_counts[p] + deletion_counts[p]) / reference_counts[p], 2)
               if reference_counts[p] else ""]
              for p in sorted(set(reference_counts) | set(insertion_counts))])
    save_csv(folder / "utterance_analysis.csv",
             ["utterance_id", "reference_phones", "S", "D", "I", "errors", "PER_percent",
              "reference", "hypothesis"], utterance_rows)
    totals = [sum(row[i] for row in utterance_rows) for i in (2, 3, 4)]
    print(f"{speaker}: {len(utterance_rows)} utterances; S={totals[0]}, D={totals[1]}, I={totals[2]}")
    return utterance_rows


def main():
    female = analyze("female")
    male = analyze("male")
    if len(female) != len(male) or len(female) != 50:
        raise ValueError("Expected 50 utterances for each speaker")
    female_by_num = {int(row[0][-4:]): row for row in female}
    male_by_num = {int(row[0][-4:]): row for row in male}
    if set(female_by_num) != set(male_by_num):
        raise ValueError("Female/male utterance numbers do not match")
    save_csv(BASE / "paired_utterance_comparison.csv",
             ["sentence_number", "female_PER_percent", "male_PER_percent",
              "female_errors", "male_errors", "male_minus_female_PER_points"],
             [[num, female_by_num[num][6], male_by_num[num][6],
               female_by_num[num][5], male_by_num[num][5],
               round(male_by_num[num][6] - female_by_num[num][6], 2)]
              for num in sorted(female_by_num)])
    print(f"Saved detailed analysis under: {BASE}")
    print("Note: multiple equally optimal alignments may exist; specific S/D/I assignments are not unique.")


if __name__ == "__main__":
    main()
