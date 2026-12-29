"""
extract_call_response_pairs.py

Phase 1 of the Neuro-Symbolic Blues Call-and-Response project.
Segment MIDI files into short phrases and produce (call, response) pairs.

Inputs:
    --input_dir  : folder containing .mid / .midi files (recursively searched,
                   so both flat folders and nested <MSD_ID>/<MD5>.mid layouts work)
    --output_dir : where exported pairs and manifest.csv are written
    --max_files  : process only this many files (start small)
    --bars_per_phrase : phrase length in bars (default 4, blues convention)
    --min_notes_per_phrase : discard phrases with fewer notes than this

Run:
    python extract_call_response_pairs.py \
        --input_dir  "C:\\Users\\ikenn\\Blues_NeSy\\hardcore_blues" \
        --output_dir "C:\\Users\\ikenn\\Blues_NeSy\\phrase_pairs_test" \
        --max_files 30 \
        --bars_per_phrase 4
"""

import argparse
import csv
import sys
from pathlib import Path

from tqdm import tqdm
from music21 import converter, stream, meter, note, chord


# ---------------------------------------------------------------------------
# 1. CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Extract call-response pairs from MIDI files.")
    p.add_argument("--input_dir", required=True,
                   help="Directory containing .mid / .midi files (searched recursively).")
    p.add_argument("--output_dir", required=True,
                   help="Where to write exported pairs and the manifest CSV.")
    p.add_argument("--max_files", type=int, default=100,
                   help="Process at most this many files (-1 for all).")
    p.add_argument("--bars_per_phrase", type=int, default=4,
                   help="Phrase length in bars. Blues convention is 4.")
    p.add_argument("--min_notes_per_phrase", type=int, default=4,
                   help="Discard phrases with fewer notes than this.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 2. Find MIDI files (recursive, so nested layouts are fine)
# ---------------------------------------------------------------------------
def find_midi_files(root: Path, max_files: int):
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in (".mid", ".midi"))
    if max_files is not None and max_files > 0:
        files = files[:max_files]
    return files


# ---------------------------------------------------------------------------
# 3. Basic validity checks
# ---------------------------------------------------------------------------
def is_usable_score(score):
    """
    Return (ok, reason). Reject files that will produce bad phrase pairs:
      - more than one time signature (bar grid ambiguous)
      - no pitched content at all
    """
    time_sigs = score.recurse().getElementsByClass(meter.TimeSignature)
    unique_ts = {(ts.numerator, ts.denominator) for ts in time_sigs}
    if len(unique_ts) == 0:
        return False, "no_time_signature"
    if len(unique_ts) > 1:
        return False, "multiple_time_signatures"

    has_notes = any(len(part.recurse().notes) > 0 for part in score.parts)
    if not has_notes:
        return False, "no_notes"

    return True, "ok"


# ---------------------------------------------------------------------------
# 4. Segment into fixed-length phrases, measured in bars (measures)
# ---------------------------------------------------------------------------
def segment_by_bars(score, bars_per_phrase: int):
    """
    Yield (start_bar, end_bar, phrase_stream, n_notes).

    Phrases are sliced from a flattened stream using cumulative measure
    offsets (in quarter-lengths), so part structure does not matter.
    """
    measures = list(score.recurse().getElementsByClass(stream.Measure))
    if not measures:
        return

    flat = score.flatten()

    bar_offsets = []
    running = 0.0
    for m in measures:
        bar_offsets.append(running)
        running += m.duration.quarterLength
    bar_offsets.append(running)  # sentinel end

    total_bars = len(measures)
    idx = 0
    while idx + bars_per_phrase <= total_bars:
        start_bar = idx
        end_bar = idx + bars_per_phrase
        start_q = bar_offsets[start_bar]
        end_q = bar_offsets[end_bar]

        phrase = flat.getElementsByOffset(
            start_q,
            end_q,
            includeEndBoundary=False,
            mustBeginInSpan=False,
        ).notesAndRests

        n_notes = sum(1 for el in phrase if isinstance(el, (note.Note, chord.Chord)))
        yield start_bar, end_bar, phrase, n_notes
        idx += bars_per_phrase


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    pairs_dir = output_dir / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.csv"

    midi_files = find_midi_files(input_dir, args.max_files)
    print(f"Found {len(midi_files)} MIDI files to process.", file=sys.stderr)

    rows = []
    n_files_ok = 0
    n_files_skipped = 0

    for midi_path in tqdm(midi_files, desc="Parsing MIDI"):
        # Build a stable file_id: parent folder name + stem, so nested layouts
        # like hardcore_blues/<MSD_ID>/<MD5>.mid produce unique IDs.
        file_id = f"{midi_path.parent.name}_{midi_path.stem}"
        try:
            score = converter.parse(str(midi_path))
        except Exception as e:
            print(f"WARN: cannot parse {midi_path}: {type(e).__name__}: {e}",
                  file=sys.stderr)
            n_files_skipped += 1
            continue

        ok, reason = is_usable_score(score)
        if not ok:
            n_files_skipped += 1
            continue

        phrases = list(segment_by_bars(score, args.bars_per_phrase))
        if len(phrases) < 2:
            n_files_skipped += 1
            continue

        file_pair_dir = pairs_dir / file_id
        file_pair_dir.mkdir(parents=True, exist_ok=True)

        pair_index = 0
        for i in range(0, len(phrases) - 1, 2):
            call_start, call_end, call_phrase, call_notes = phrases[i]
            resp_start, resp_end, resp_phrase, resp_notes = phrases[i + 1]

            if call_notes < args.min_notes_per_phrase:
                continue
            if resp_notes < args.min_notes_per_phrase:
                continue

            call_stream = stream.Stream()
            for el in call_phrase:
                call_stream.append(el)
            resp_stream = stream.Stream()
            for el in resp_phrase:
                resp_stream.append(el)

            call_mid = file_pair_dir / f"call_{pair_index:03d}.mid"
            resp_mid = file_pair_dir / f"response_{pair_index:03d}.mid"
            try:
                call_stream.write("midi", fp=str(call_mid))
                resp_stream.write("midi", fp=str(resp_mid))
            except Exception:
                continue

            rows.append({
                "file_id": file_id,
                "source_path": str(midi_path),
                "pair_index": pair_index,
                "call_start_bar": call_start,
                "call_end_bar": call_end,
                "response_start_bar": resp_start,
                "response_end_bar": resp_end,
                "call_num_notes": call_notes,
                "response_num_notes": resp_notes,
                "call_midi_path": str(call_mid),
                "response_midi_path": str(resp_mid),
            })
            pair_index += 1

        if pair_index > 0:
            n_files_ok += 1
        else:
            n_files_skipped += 1

    fieldnames = [
        "file_id", "source_path", "pair_index",
        "call_start_bar", "call_end_bar",
        "response_start_bar", "response_end_bar",
        "call_num_notes", "response_num_notes",
        "call_midi_path", "response_midi_path",
    ]
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nDone.", file=sys.stderr)
    print(f"  Files processed OK : {n_files_ok}", file=sys.stderr)
    print(f"  Files skipped      : {n_files_skipped}", file=sys.stderr)
    print(f"  Total pairs written: {len(rows)}", file=sys.stderr)
    print(f"  Manifest           : {manifest_path}", file=sys.stderr)
    print(f"  Pair MIDIs         : {pairs_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()