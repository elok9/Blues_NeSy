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
import hashlib
import math
import sys
from pathlib import Path

import mido
from tqdm import tqdm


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
    """
    Return (files, n_duplicates). Files with identical contents are used once,
    so the same file cannot end up in both training and test data.
    """
    files = []
    seen = set()
    n_duplicates = 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in (".mid", ".midi"):
            continue
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:
            n_duplicates += 1
            continue
        seen.add(digest)
        files.append(p)
    if max_files is not None and max_files > 0:
        files = files[:max_files]
    return files, n_duplicates


# ---------------------------------------------------------------------------
# 3. Read a MIDI file and check it
# ---------------------------------------------------------------------------
def read_tracks(midi):
    """Return each track as a list of (absolute_tick, message)."""
    tracks = []
    for track in midi.tracks:
        tick = 0
        events = []
        for msg in track:
            tick += msg.time
            events.append((tick, msg))
        tracks.append(events)
    return tracks


def is_note_on(msg):
    return msg.type == "note_on" and msg.velocity > 0


def is_note_off(msg):
    return msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)


def check_song(tracks):
    """
    Return (time_signature, reason). time_signature is None if the file would
    produce bad phrase pairs:
      - more than one time signature (bar grid ambiguous)
      - no notes at all
    A file that names no time signature is 4/4, as the MIDI standard says.
    """
    messages = [msg for events in tracks for _, msg in events]
    unique_ts = {(m.numerator, m.denominator) for m in messages
                 if m.type == "time_signature"}
    if len(unique_ts) > 1:
        return None, "multiple_time_signatures"
    if not any(is_note_on(m) for m in messages):
        return None, "no_notes"
    return (unique_ts.pop() if unique_ts else (4, 4)), "ok"


# ---------------------------------------------------------------------------
# 4. Segment into fixed-length phrases, measured in bars
# ---------------------------------------------------------------------------
def segment_by_bars(tracks, ticks_per_beat: int, time_signature, bars_per_phrase: int):
    """
    Yield (start_bar, end_bar, phrase_midi, n_notes).

    ticks_per_beat counts ticks in a quarter note, so a bar of n/d lasts
    ticks_per_beat * 4 * n / d ticks.
    """
    numerator, denominator = time_signature
    ticks_per_bar = ticks_per_beat * 4 * numerator / denominator
    last_tick = max(tick for events in tracks for tick, msg in events
                    if is_note_on(msg) or is_note_off(msg))
    total_bars = math.ceil(last_tick / ticks_per_bar)

    for start_bar in range(0, total_bars - bars_per_phrase + 1, bars_per_phrase):
        end_bar = start_bar + bars_per_phrase
        phrase, n_notes = slice_song(
            tracks, ticks_per_beat,
            round(start_bar * ticks_per_bar), round(end_bar * ticks_per_bar))
        yield start_bar, end_bar, phrase, n_notes


def slice_song(tracks, ticks_per_beat: int, start: int, end: int):
    """
    Copy the notes that begin in [start, end) into a new MIDI file.

    Every note keeps its own start time, measured from the start of the phrase,
    and its own track and channel, so chords and overlapping instruments still
    sound together. Notes that ring past the end are shortened to stop there.
    Settings made earlier in the song (tempo, instrument, volume, pitch bend)
    are repeated at the start of the phrase.
    """
    phrase = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)
    n_notes = 0
    for events in tracks:
        settings = {}   # latest value of each setting before the phrase
        out = []        # (tick, order, message); order: offs, settings, ons
        sounding = {}   # (channel, pitch) -> start ticks, None if before phrase

        for tick, msg in events:
            if tick >= end and not is_note_off(msg):
                continue
            if is_note_on(msg):
                inside = tick >= start
                sounding.setdefault((msg.channel, msg.note), []).append(
                    tick if inside else None)
                if inside:
                    out.append((tick - start, 2, msg))
                    n_notes += 1
            elif is_note_off(msg):
                begun = sounding.get((msg.channel, msg.note))
                if begun:
                    note_start = begun.pop(0)
                    if note_start is not None:
                        off = max(min(tick, end), note_start + 1)
                        out.append((off - start, 0, msg))
            elif msg.type in ("sysex", "end_of_track"):
                continue
            elif tick < start:
                key = (msg.type, getattr(msg, "channel", None),
                       getattr(msg, "control", None), getattr(msg, "note", None))
                settings.pop(key, None)
                settings[key] = msg
            else:
                out.append((tick - start, 1, msg))

        # Close notes that the song never switched off.
        for (channel, pitch), begun in sounding.items():
            for note_start in begun:
                if note_start is not None:
                    out.append((end - start, 0, mido.Message(
                        "note_off", channel=channel, note=pitch)))

        out = [(0, 1, msg) for msg in settings.values()] + out
        out.sort(key=lambda e: e[:2])

        track = mido.MidiTrack()
        now = 0
        for tick, _, msg in out:
            track.append(msg.copy(time=tick - now))
            now = tick
        track.append(mido.MetaMessage("end_of_track", time=end - start - now))
        phrase.tracks.append(track)
    return phrase, n_notes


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

    midi_files, n_duplicates = find_midi_files(input_dir, args.max_files)
    print(f"Ignored {n_duplicates} duplicate files.", file=sys.stderr)
    print(f"Found {len(midi_files)} MIDI files to process.", file=sys.stderr)

    rows = []
    n_files_ok = 0
    n_files_skipped = 0

    for midi_path in tqdm(midi_files, desc="Parsing MIDI"):
        # Build a stable file_id: parent folder name + stem, so nested layouts
        # like hardcore_blues/<MSD_ID>/<MD5>.mid produce unique IDs.
        file_id = f"{midi_path.parent.name}_{midi_path.stem}"
        try:
            midi = mido.MidiFile(str(midi_path), clip=True)
            tracks = read_tracks(midi)
        except Exception as e:
            print(f"WARN: cannot parse {midi_path}: {type(e).__name__}: {e}",
                  file=sys.stderr)
            n_files_skipped += 1
            continue

        time_signature, reason = check_song(tracks)
        if time_signature is None:
            n_files_skipped += 1
            continue

        phrases = list(segment_by_bars(
            tracks, midi.ticks_per_beat, time_signature, args.bars_per_phrase))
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

            call_mid = file_pair_dir / f"call_{pair_index:03d}.mid"
            resp_mid = file_pair_dir / f"response_{pair_index:03d}.mid"
            try:
                call_phrase.save(str(call_mid))
                resp_phrase.save(str(resp_mid))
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