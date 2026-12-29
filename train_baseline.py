"""
train_baseline.py

Trains the neural-only baseline on the call/response pairs and measures it.

Run:
    python train_baseline.py --pairs_dir melody_pairs_large --output_dir baseline

Outputs:
    <output_dir>/model.pt        the trained network
    <output_dir>/splits.csv      which songs were used for what
    <output_dir>/history.csv     loss after every pass over the data
    <output_dir>/results.json    how the model did on songs it never saw
    <output_dir>/samples/        test calls with the real and the generated answer
"""

import argparse
import copy
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from lstm_model import ResponseLSTM, generate_response, save_model
from melody_data import (ANSWER, FIRST_LENGTH, FIRST_PITCH, FIRST_POSITION,
                         KEY_SHIFTS, PAD, STEPS_PER_BAR, VOCAB_SIZE,
                         encode, fits, load_pairs, read_titles, snippets,
                         split_songs, write_notes)

KEYS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
ROOTS = {"I": 0, "ii": 2, "IV": 5, "V": 7}
DOMINANT_7TH = (0, 4, 7, 10)
BLUES_NOTES = {0, 2, 3, 4, 5, 6, 7, 9, 10}     # blues and mixolydian scales


def parse_args():
    p = argparse.ArgumentParser(description="Train the neural-only baseline.")
    p.add_argument("--pairs_dir", required=True,
                   help="Folder made by extract_melody_pairs.py.")
    p.add_argument("--output_dir", required=True, help="Where to write the results.")
    p.add_argument("--h5_dir", default="lmd_matched_h5",
                   help="Song metadata, used to spot versions of the same song.")
    p.add_argument("--max_epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=5,
                   help="Stop after this many passes without improvement.")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Training
# ---------------------------------------------------------------------------
def batches(sequences, size, rng=None):
    """Group sequences of similar length and pad them into tensors."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if rng:
        rng.shuffle(groups)
    for g in groups:
        longest = max(len(sequences[i]) for i in g)
        yield torch.tensor([sequences[i] + [PAD] * (longest - len(sequences[i]))
                            for i in g])


def response_loss(score, sequences):
    """
    Average loss per response token. `score` maps a batch to log-probabilities
    for every next token.
    """
    total, count = 0.0, 0
    for batch in batches(sequences, 64):
        inputs, targets = batch[:, :-1], batch[:, 1:]
        in_response = (inputs == ANSWER).cumsum(1).bool() & (targets != PAD)
        picked = score(inputs).gather(2, targets.unsqueeze(2)).squeeze(2)
        total -= picked[in_response].sum().item()
        count += in_response.sum().item()
    return total / count


def model_score(model):
    @torch.no_grad()
    def score(inputs):
        model.eval()
        return model(inputs)[0].log_softmax(2)
    return score


def frequency_score(sequences):
    """
    The simplest possible guesser: after a given kind of token, guess by how
    common each token is in the training data.
    """
    def kind(token):
        return "answer" if token == ANSWER else (
            "position" if FIRST_POSITION <= token < FIRST_PITCH
            else "pitch" if FIRST_PITCH <= token < FIRST_LENGTH
            else "length")
    counts = {}
    for s in sequences:
        for a, b in zip(s, s[1:]):
            counts.setdefault(kind(a), torch.full((VOCAB_SIZE,), 0.1))[b] += 1
    logs = {k: (c / c.sum()).log() for k, c in counts.items()}

    def score(inputs):
        return torch.stack([torch.stack([logs[kind(t)] for t in row])
                            for row in inputs.tolist()])
    return score


def train(model, train_seqs, val_seqs, args, rng):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    loss_of = nn.CrossEntropyLoss(ignore_index=PAD)
    best, best_weights, waited, history = math.inf, None, 0, []
    for epoch in range(1, args.max_epochs + 1):
        began, total, n = time.time(), 0.0, 0
        model.train()
        for batch in batches(train_seqs, 64, rng):
            logits, _ = model(batch[:, :-1])
            loss = loss_of(logits.flatten(0, 1), batch[:, 1:].flatten())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total, n = total + loss.item(), n + 1
        val = response_loss(model_score(model), val_seqs)
        history.append({"epoch": epoch, "train_loss": round(total / n, 4),
                        "val_response_loss": round(val, 4),
                        "seconds": round(time.time() - began, 1)})
        print(f"  pass {epoch:2}: training loss {total / n:.3f}, "
              f"validation loss {val:.3f} ({time.time() - began:.0f} s)", flush=True)
        if val < best:
            best, best_weights, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= args.patience:
                break
    model.load_state_dict(best_weights)
    return history


# ---------------------------------------------------------------------------
# 2. Measuring the music
# ---------------------------------------------------------------------------
def describe(responses, known):
    """
    Simple numbers about (pair, response) items. `known` holds the snippets of
    the training songs, to see how much is copied.
    """
    n_notes = in_chord = in_scale = 0
    all_snippets = []
    for pair, notes in responses:
        key = KEYS.index(pair.key)
        for step, pitch, _ in notes:
            degree = (pitch - key) % 12
            chord = pair.chords[2 + step // STEPS_PER_BAR]
            n_notes += 1
            in_scale += degree in BLUES_NOTES
            in_chord += chord in ROOTS and (degree - ROOTS[chord]) % 12 in DOMINANT_7TH
        all_snippets += snippets(notes)
    pitches = Counter((p - KEYS.index(pair.key)) % 12
                      for pair, notes in responses for _, p, _ in notes)
    entropy = -sum(c / n_notes * math.log2(c / n_notes) for c in pitches.values())
    share = 100 / max(1, len(all_snippets))
    return {
        "notes_per_response": round(n_notes / len(responses), 1),
        "chord_tones_percent": round(100 * in_chord / n_notes, 1),
        "blues_scale_percent": round(100 * in_scale / n_notes, 1),
        "pitch_variety_bits": round(entropy, 2),
        "different_snippets_percent": round(share * len(set(all_snippets)), 1),
        "snippets_from_training_percent": round(
            share * sum(s in known for s in all_snippets), 1),
    }


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    out = Path(args.output_dir)
    if (out / "model.pt").exists():
        sys.exit(f"{out} already holds a trained model. Choose a new --output_dir.")
    (out / "samples").mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    pairs = load_pairs(args.pairs_dir)
    titles = read_titles(pairs, args.h5_dir) if Path(args.h5_dir).is_dir() else {}
    part = split_songs(pairs, titles, args.seed)
    split = {name: [p for p in pairs if part[p.file_id] == name]
             for name in ("train", "val", "test")}
    print(f"{len(pairs)} pairs. Titles found for {len(titles)} of {len(part)} songs.")
    for name, chosen in split.items():
        print(f"  {name:5}: {len(chosen):4} pairs from "
              f"{len({p.file_id for p in chosen})} files")
        if not chosen:
            sys.exit("Not enough songs to split.")
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_id", "part", "title"])
        writer.writerows((k, v, titles.get(k, "")) for k, v in sorted(part.items()))

    train_seqs = [encode(p, s) for p in split["train"] for s in KEY_SHIFTS if fits(p, s)]
    val_seqs = [encode(p) for p in split["val"]]
    test_seqs = [encode(p) for p in split["test"]]
    print(f"  {len(train_seqs)} training examples after moving them to all 12 keys\n")

    model = ResponseLSTM()
    history = train(model, train_seqs, val_seqs, args, rng)
    save_model(model, out / "model.pt")
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)

    print("\nWriting responses to the test calls ...", flush=True)
    dice = torch.Generator().manual_seed(args.seed)
    known = set().union(*(snippets(p.call) | snippets(p.response) for p in split["train"]))
    generated = [(p, generate_response(model, p.call, generator=dice))
                 for p in split["test"] for _ in range(4)]
    shuffled = rng.sample(split["test"], len(split["test"]))
    results = {
        "pairs": {name: len(chosen) for name, chosen in split.items()},
        "passes": len(history),
        "test_response_loss": {
            "model": round(response_loss(model_score(model), test_seqs), 4),
            "guessing_by_frequency": round(
                response_loss(frequency_score(train_seqs), test_seqs), 4),
            # If the model listens to the call, a wrong call makes it worse.
            "model_given_the_wrong_call": round(response_loss(model_score(model), [
                encode(p._replace(call=q.call)) for p, q in zip(split["test"], shuffled)
            ]), 4),
        },
        "real_responses": describe([(p, p.response) for p in split["test"]], known),
        "generated_responses": describe(generated, known),
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    for i, (pair, notes) in enumerate(generated[::4][:20]):
        name = f"{i:02d}_{pair.file_id[:18]}_{pair.pair_index:03d}"
        write_notes(out / "samples" / f"{name}_real.mid", [pair.call, pair.response])
        write_notes(out / "samples" / f"{name}_generated.mid", [pair.call, notes])
    print(json.dumps(results, indent=2))
    print(f"\nDone. Everything is in {out}")


if __name__ == "__main__":
    main()
