"""
compare_strengths.py

Answers the test calls at several rule strengths and measures what changes.
Strength 0 is the neural-only baseline.

Run:
    python compare_strengths.py --pairs_dir melody_pairs_large --model_dir baseline --output_dir strengths

Measures, each with a 95% range:

    Control      how often the notes follow each rule. These are the very things
                 the dial pushes on, so they show that it works, not that the
                 music is better.
    Coherence    things no rule asks for directly, although the chord and scale
                 rules help the first two along:
                 - shared_pitches: how alike the notes of call and response are
                 - ends_at_home: responses whose last note is in the I chord
                 - surprise: how unlikely the response is to the network alone;
                   a sharp rise means the rules are overruling what it learned
    Diversity    how much 8 responses to the same call differ from each other,
                 and how varied the pitches are

Outputs:
    <output_dir>/strengths.csv   the table, with real responses for comparison
    <output_dir>/samples/        the same calls answered at every strength
"""

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import torch

from blues_rules import (KEYS, Steering, follows_chord, follows_echo,
                         follows_leap, follows_scale)
from lstm_model import generate_response, load_model
from melody_data import (ANSWER, END, START, load_pairs, notes_to_tokens,
                         write_notes)

STRENGTHS = [0, 0.5, 1, 2, 4, 8]


def parse_args():
    p = argparse.ArgumentParser(description="Compare rule strengths on the test songs.")
    p.add_argument("--pairs_dir", required=True)
    p.add_argument("--model_dir", required=True, help="Folder made by train_baseline.py.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    p.add_argument("--responses", type=int, default=8, help="Responses per call.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def percent(answers):
    answers = [a for a in answers if a is not None]
    return 100 * sum(answers) / len(answers) if answers else None


def pitch_counts(notes):
    counts = Counter(p % 12 for _, p, _ in notes)
    size = math.sqrt(sum(c * c for c in counts.values()))
    return {p: c / size for p, c in counts.items()}


@torch.no_grad()
def surprise(model, call, response):
    """Average loss per response token, for the network without rules."""
    tokens = encode_response(call, response)
    logits, _ = model(torch.tensor([tokens[:-1]]))
    losses = -logits[0].log_softmax(1)[range(len(tokens) - 1), tokens[1:]]
    return losses[tokens.index(ANSWER):].mean().item()


def encode_response(call, response):
    return [START] + notes_to_tokens(call) + [ANSWER] + notes_to_tokens(response) + [END]


def measure_one(model, pair, notes):
    """Measures of a single response."""
    key, chords = KEYS.index(pair.key), pair.chords[2:]
    a, b = pitch_counts(pair.call), pitch_counts(notes)
    return {
        "chord_percent": percent([follows_chord(p, s, key, chords) for s, p, _ in notes]),
        "scale_percent": percent([follows_scale(p, key) for _, p, _ in notes]),
        "leap_percent": percent([follows_leap(y[1], x[1]) for x, y in zip(notes, notes[1:])]),
        "echo_percent": percent([follows_echo(s, pair.call) for s, _, _ in notes]),
        "shared_pitches": sum(a[p] * b.get(p, 0) for p in a),
        "ends_at_home_percent": 100.0 * ((notes[-1][1] - key) % 12 in (0, 4, 7)),
        "surprise": surprise(model, pair.call, notes),
        "notes": len(notes),
    }


def measure_group(notes_list):
    """How different several responses to one call are: 0 same, 1 nothing shared."""
    sets = [{(s // 3, p) for s, p, _ in notes} for notes in notes_list]
    gaps = [1 - len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
    pitches = Counter(p % 12 for notes in notes_list for _, p, _ in notes)
    n = sum(pitches.values())
    return {"difference_between_responses": sum(gaps) / len(gaps),
            "pitch_variety_bits": -sum(c / n * math.log2(c / n) for c in pitches.values())}


def summarise(rows, rng):
    """
    Average each measure over calls, with a 95% range. The range comes from
    redrawing whole songs, because pairs from one song are alike.
    """
    songs = defaultdict(list)
    for row in rows:
        songs[row["song"]].append(row)
    names = sorted(songs)
    draws = [names] + [rng.choices(names, k=len(names)) for _ in range(1000)]
    result = {}
    for measure in [m for m in rows[0] if m != "song"]:
        means = []
        for draw in draws:
            values = [r[measure] for s in draw for r in songs[s] if r[measure] is not None]
            if values:
                means.append(sum(values) / len(values))
        spread = sorted(means[1:])
        result[measure] = (means[0], spread[int(0.025 * len(spread))],
                           spread[int(0.975 * len(spread))])
    return result


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if (out / "strengths.csv").exists():
        sys.exit(f"{out} already holds results. Choose a new --output_dir.")
    (out / "samples").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    model = load_model(Path(args.model_dir) / "model.pt")
    with open(Path(args.model_dir) / "splits.csv", encoding="utf-8") as f:
        songs = {r["file_id"]: r["title"] or r["file_id"]
                 for r in csv.DictReader(f) if r["part"] == "test"}
    pairs = [p for p in load_pairs(args.pairs_dir) if p.file_id in songs]
    print(f"{len(pairs)} test calls from {len(set(songs.values()))} songs, "
          f"{args.responses} responses each\n")

    # One call per song first, so the samples are varied.
    seen, sample_calls = Counter(), []
    for i, p in enumerate(pairs):
        sample_calls.append((seen[p.file_id], i))
        seen[p.file_id] += 1
    sample_calls = [i for _, i in sorted(sample_calls)[:12]]

    real_rows = [{"song": songs[p.file_id], **measure_one(model, p, p.response)}
                 for p in pairs]
    table = [("real", summarise(real_rows, rng))]
    for n, i in enumerate(sample_calls):
        write_notes(out / "samples" / f"{n:02d}_real.mid",
                    [pairs[i].call, pairs[i].response])

    for strength in args.strengths:
        rows = []
        for i, pair in enumerate(pairs):
            answers = []
            for k in range(args.responses):
                # The same dice at every strength, so only the rules differ.
                dice = torch.Generator().manual_seed(1000 * (args.seed + 1) * i + k)
                answers.append(generate_response(
                    model, pair.call, generator=dice, steering=Steering(pair, strength)))
            each = [measure_one(model, pair, a) for a in answers]
            row = {"song": songs[pair.file_id]}
            for m in each[0]:
                values = [e[m] for e in each if e[m] is not None]
                row[m] = sum(values) / len(values) if values else None
            row.update(measure_group(answers))
            rows.append(row)
            if i in sample_calls:
                write_notes(out / "samples" / f"{sample_calls.index(i):02d}_strength_{strength:g}.mid",
                            [pair.call, answers[0]])
        table.append((f"{strength:g}", summarise(rows, rng)))
        print(f"  strength {strength:g} done", flush=True)

    measures = list(table[-1][1])
    with open(out / "strengths.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["strength"] + [x for m in measures for x in (m, m + "_low", m + "_high")])
        for name, result in table:
            writer.writerow([name] + [round(v, 3) for m in measures
                                      for v in result.get(m, (math.nan,) * 3)])

    print(f"\n{'':30}" + "".join(f"{name:>24}" for name, _ in table))
    for m in measures:
        cells = ["%.4g (%.3g-%.3g)" % r[m] if m in r else "-" for _, r in table]
        print(f"{m:30}" + "".join(f"{c:>24}" for c in cells))
    print(f"\nDone. Everything is in {out}")


if __name__ == "__main__":
    main()
