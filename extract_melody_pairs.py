"""
extract_melody_pairs.py

Keeps only the 12-bar blues songs, finds the melody, and cuts call and response
pairs out of it.

In a 12-bar blues the call and its answer sit inside each 4-bar line:

    line 1 (bars 1-4)     call = bars 1-2    response = bars 3-4
    line 2 (bars 5-8)     call = bars 5-6    response = bars 7-8
    line 3 (bars 9-12)    call = bars 9-10   response = bars 11-12

The call comes from the melody. So does the response, unless the melody falls
silent there. Then the answer is taken from the instrument that best fills the
gap, as when a guitar answers a singer.

Run:
    python extract_melody_pairs.py --input_dir hardcore_blues --output_dir melody_pairs

Outputs:
    <output_dir>/songs.csv      one row per song: 12-bar or not, and why
    <output_dir>/manifest.csv   one row per pair
    <output_dir>/pairs/         the MIDI files, one melody line each
"""

import argparse
import csv
import sys
from collections import Counter, namedtuple
from pathlib import Path

import mido
from tqdm import tqdm

from extract_call_response_pairs import check_song, find_midi_files, read_tracks
from twelve_bar import (DRUM_CHANNEL, FORM, KEY_NAMES, Note, chord_scores,
                        find_choruses, read_voices)

BARS_PER_LINE = 4
CALL_BARS = 2
DEGREES = {0: "I", 2: "ii", 5: "IV", 7: "V"}

# Track names that say what the track is.
MELODY_WORDS = ("melod", "vocal", "vox", "voice", "singer", "lead voc")
NOT_MELODY_WORDS = ("back", "bkg", "bgv", "harm", "choir", "chorus", "echo",
                    "bass", "drum", "perc", "rhythm", "string", "pad")

Song = namedtuple("Song", "file_id voices ticks_per_beat ticks_per_bar "
                          "time_signature tempos")


def parse_args():
    p = argparse.ArgumentParser(
        description="Extract call-response melody pairs from 12-bar blues songs.")
    p.add_argument("--input_dir", required=True,
                   help="Directory containing .mid / .midi files (searched recursively).")
    p.add_argument("--output_dir", required=True,
                   help="Where to write the pairs, songs.csv and manifest.csv.")
    p.add_argument("--max_files", type=int, default=-1,
                   help="Process at most this many files (-1 for all).")
    p.add_argument("--min_notes", type=int, default=3,
                   help="Skip a pair if its call or response has fewer notes.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 1. Which voice is the melody?
# ---------------------------------------------------------------------------
def melody_score(voice, start, end, ticks_per_bar, use_names=True):
    """
    Score how much a voice behaves like a sung or solo melody between two
    ticks, or return None if it cannot be one. Roughly 0 to 1, plus or minus 1
    when the track name says what it is.
    """
    if voice.channel == DRUM_CHANNEL or 32 <= voice.program <= 39 \
            or voice.program >= 112:            # drums, basses, sound effects
        return None
    notes = [n for n in voice.notes if start <= n.start < end]
    if len(notes) < 3:
        return None
    n_bars = (end - start) / ticks_per_bar

    onsets = {}
    for n in notes:
        onsets.setdefault(n.start, []).append(n.pitch)
    single = sum(len(p) == 1 for p in onsets.values()) / len(onsets)

    top = [max(p) for _, p in sorted(onsets.items())]
    middle = sorted(top)[len(top) // 2]
    if middle < 48:                             # below C3: a bass line
        return None
    register = 1 - min(abs(middle - 67) / 24, 1)

    per_bar = Counter(int((t - start) // ticks_per_bar) for t in onsets)
    density = len(onsets) / n_bars
    density_fit = min(density / 3, 1) if density < 8 else max(0, 1 - (density - 8) / 8)
    coverage = len(per_bar) / n_bars

    # Riffs and comping repeat the same bar; melodies rarely do.
    bars = {}
    for t, p in onsets.items():
        bar, position = divmod(t - start, ticks_per_bar)
        bars.setdefault(bar, []).append((round(16 * position / ticks_per_bar), max(p)))
    variety = len({tuple(sorted(b)) for b in bars.values()}) / len(bars)

    score = (0.35 * single + 0.2 * register + 0.15 * density_fit
             + 0.1 * coverage + 0.2 * variety)
    if use_names:
        name = voice.name.lower()
        if any(w in name for w in NOT_MELODY_WORDS):
            score -= 1
        elif any(w in name for w in MELODY_WORDS):
            score += 1
    return score


def rank_melody_voices(voices, start, end, ticks_per_bar, use_names=True):
    """Return the possible melody voices between two ticks, best first."""
    scored = []
    for voice in voices:
        score = melody_score(voice, start, end, ticks_per_bar, use_names)
        if score is not None:
            scored.append((score, voice))
    scored.sort(key=lambda s: -s[0])
    return [voice for _, voice in scored]


# ---------------------------------------------------------------------------
# 2. Cut one phrase
# ---------------------------------------------------------------------------
def melody_line(voice, start, end, ticks_per_beat):
    """
    Return the notes that begin in [start, end) as one line, counted from
    start. Where notes begin together the highest is kept, and every note stops
    when the next one begins.
    """
    together = ticks_per_beat / 16
    line = []
    for n in voice.notes:
        if not start <= n.start < end:
            continue
        if line and n.start - line[-1].start <= together:
            if n.pitch > line[-1].pitch:
                line[-1] = Note(line[-1].start, n.end, n.pitch, n.velocity)
            continue
        line.append(n)
    stops = [n.start for n in line[1:]] + [end]
    return [Note(n.start - start, min(n.end, stop) - start, n.pitch, n.velocity)
            for n, stop in zip(line, stops)]


def write_phrase(path, notes, length, song, program, start):
    """Save one phrase as a MIDI file that lasts exactly `length` ticks."""
    tempo = 500000
    for tick, value in song.tempos:
        if tick <= start:
            tempo = value
    events = [(n.start, 1, mido.Message("note_on", note=n.pitch, velocity=n.velocity))
              for n in notes]
    events += [(n.end, 0, mido.Message("note_off", note=n.pitch)) for n in notes]
    events.sort(key=lambda e: e[:2])

    numerator, denominator = song.time_signature
    track = mido.MidiTrack([
        mido.MetaMessage("set_tempo", tempo=tempo),
        mido.MetaMessage("time_signature", numerator=numerator,
                         denominator=denominator),
        mido.Message("program_change", program=program),
    ])
    now = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - now))
        now = tick
    track.append(mido.MetaMessage("end_of_track", time=length - now))
    midi = mido.MidiFile(type=0, ticks_per_beat=song.ticks_per_beat)
    midi.tracks.append(track)
    midi.save(str(path))


# ---------------------------------------------------------------------------
# 3. Cut all pairs of one song
# ---------------------------------------------------------------------------
def pairs_of_song(song, choruses, min_notes):
    """Yield one dict per pair."""
    def tick(bar):
        return round(bar * song.ticks_per_bar)

    n_bars = max(c.start_bar for c in choruses) + 12
    scores = chord_scores(song.voices, song.ticks_per_bar, n_bars)

    for number, chorus in enumerate(choruses, start=1):
        first = chorus.start_bar
        ranked = rank_melody_voices(song.voices, tick(first), tick(first + 12),
                                    song.ticks_per_bar)
        if not ranked:
            continue
        melody = ranked[0]
        for line in range(3):
            call_bar = first + line * BARS_PER_LINE
            answer_bar = call_bar + CALL_BARS
            end_bar = call_bar + BARS_PER_LINE

            call = melody_line(melody, tick(call_bar), tick(answer_bar),
                               song.ticks_per_beat)
            if len(call) < min_notes:
                continue

            for voice in [melody] + rank_melody_voices(
                    song.voices, tick(answer_bar), tick(end_bar), song.ticks_per_bar):
                response = melody_line(voice, tick(answer_bar), tick(end_bar),
                                       song.ticks_per_beat)
                if len(response) >= min_notes:
                    break
            else:
                continue

            chords = []
            for i in range(line * BARS_PER_LINE, (line + 1) * BARS_PER_LINE):
                row = scores[first + i]
                allowed = FORM[i] or tuple(DEGREES)
                chords.append(DEGREES[max(
                    allowed, key=lambda a: row[(chorus.key + a) % 12])] if row else "-")

            yield {
                "chorus": number, "line": line + 1,
                "key": KEY_NAMES[chorus.key], "chords": " ".join(chords),
                "call_start_bar": call_bar, "response_start_bar": answer_bar,
                "end_bar": end_bar,
                "call": call, "response": response,
                "call_voice": melody, "response_voice": voice,
                "call_ticks": (tick(call_bar), tick(answer_bar)),
                "response_ticks": (tick(answer_bar), tick(end_bar)),
                "key_number": chorus.key,
            }


def fingerprint(pair, ticks_per_beat):
    """The same call and response, in any key or tempo, gives the same value."""
    def shape(notes):
        return tuple((round(12 * n.start / ticks_per_beat),
                      (n.pitch - pair["key_number"]) % 12) for n in notes)
    return shape(pair["call"]), shape(pair["response"])


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def load_song(path):
    """Return (song, choruses, reason)."""
    try:
        midi = mido.MidiFile(str(path), clip=True)
        tracks = read_tracks(midi)
        time_signature, reason = check_song(tracks)
        if time_signature is None:
            return None, [], reason
        numerator, denominator = time_signature
        ticks_per_bar = midi.ticks_per_beat * 4 * numerator / denominator
        voices = read_voices(tracks)
        choruses = find_choruses(voices, ticks_per_bar)
    except Exception as e:      # damaged files are common in this dataset
        return None, [], f"unreadable ({type(e).__name__})"
    tempos = sorted((t, m.tempo) for events in tracks for t, m in events
                    if m.type == "set_tempo")
    song = Song(f"{path.parent.name}_{path.stem}", voices, midi.ticks_per_beat,
                ticks_per_bar, time_signature, tempos)
    return song, choruses, "12_bar" if choruses else "not_12_bar"


PAIR_FIELDS = ["file_id", "pair_index", "chorus", "line", "key", "chords",
               "call_start_bar", "response_start_bar", "end_bar",
               "call_track", "call_program", "response_track", "response_program",
               "response_from", "call_num_notes", "response_num_notes",
               "call_midi_path", "response_midi_path", "source_path"]
SONG_FIELDS = ["file_id", "result", "time_signature", "num_choruses", "key",
               "melody_track", "num_pairs", "source_path"]


def main():
    args = parse_args()
    out = Path(args.output_dir)
    if (out / "manifest.csv").exists():
        sys.exit(f"{out} already holds pairs. Choose a new --output_dir, or "
                 "delete that folder first.")
    (out / "pairs").mkdir(parents=True, exist_ok=True)

    files, n_duplicates = find_midi_files(Path(args.input_dir), args.max_files)
    print(f"{len(files)} different MIDI files ({n_duplicates} duplicates ignored).")

    song_rows, pair_rows, seen, n_repeats = [], [], set(), 0
    for path in tqdm(files, desc="Songs"):
        song, choruses, result = load_song(path)
        kept = 0
        melodies = Counter()
        if choruses:
            for pair in pairs_of_song(song, choruses, args.min_notes):
                mark = fingerprint(pair, song.ticks_per_beat)
                if mark in seen:
                    n_repeats += 1
                    continue
                seen.add(mark)

                folder = out / "pairs" / song.file_id
                folder.mkdir(exist_ok=True)
                row = {"file_id": song.file_id, "pair_index": kept,
                       "source_path": str(path),
                       "response_from": "melody" if pair["response_voice"]
                       is pair["call_voice"] else "other instrument"}
                row.update({k: pair[k] for k in PAIR_FIELDS if k in pair})
                for part in ("call", "response"):
                    file = folder / f"{part}_{kept:03d}.mid"
                    start, end = pair[part + "_ticks"]
                    voice = pair[part + "_voice"]
                    write_phrase(file, pair[part], end - start, song,
                                 voice.program, start)
                    row[part + "_midi_path"] = file.relative_to(out).as_posix()
                    row[part + "_num_notes"] = len(pair[part])
                    row[part + "_track"] = voice.name
                    row[part + "_program"] = voice.program
                pair_rows.append(row)
                melodies[pair["call_voice"].name] += 1
                kept += 1

        song_rows.append({
            "file_id": f"{path.parent.name}_{path.stem}", "result": result,
            "time_signature": "%d/%d" % song.time_signature if song else "",
            "num_choruses": len(choruses),
            "key": KEY_NAMES[Counter(c.key for c in choruses).most_common(1)[0][0]]
            if choruses else "",
            "melody_track": melodies.most_common(1)[0][0] if melodies else "",
            "num_pairs": kept, "source_path": str(path),
        })

    for name, fields, rows in (("songs.csv", SONG_FIELDS, song_rows),
                               ("manifest.csv", PAIR_FIELDS, pair_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("\nDone.")
    for result, count in Counter(r["result"] for r in song_rows).most_common():
        print(f"  {result:28}: {count}")
    print(f"  Songs that gave pairs       : {sum(r['num_pairs'] > 0 for r in song_rows)}")
    print(f"  Pairs written               : {len(pair_rows)}")
    print(f"  Exact repeats left out      : {n_repeats}")
    for source, count in Counter(r["response_from"] for r in pair_rows).items():
        print(f"  Response from {source:14}: {count}")


if __name__ == "__main__":
    main()
