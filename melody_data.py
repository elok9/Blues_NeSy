"""
melody_data.py

Turns the call/response pairs into numbers a neural network can learn from,
and splits them into training, validation and test songs.

A pair becomes one sequence of tokens:

    START  <call notes>  ANSWER  <response notes>  END

and every note becomes three tokens: where it starts, its pitch, its length.
Positions use 48 steps per bar, which fits both straight and swung rhythms.
"""

import csv
import random
import re
from collections import Counter, defaultdict, namedtuple
from pathlib import Path

import mido

STEPS_PER_BAR = 48
PHRASE_BARS = 2
PHRASE_STEPS = STEPS_PER_BAR * PHRASE_BARS
LENGTHS = [1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 36, 48, 60, 72, 96]
LOWEST, HIGHEST = 36, 96                    # pitches the model can use

# Token numbers.
PAD, START, ANSWER, END = 0, 1, 2, 3
FIRST_POSITION = 4
FIRST_PITCH = FIRST_POSITION + PHRASE_STEPS
FIRST_LENGTH = FIRST_PITCH + HIGHEST - LOWEST + 1
VOCAB_SIZE = FIRST_LENGTH + len(LENGTHS)

KEY_SHIFTS = range(-5, 7)                   # the 12 keys

# A note as (start step, pitch, length in steps).
Pair = namedtuple("Pair", "file_id pair_index line key chords call response")


# ---------------------------------------------------------------------------
# 1. MIDI <-> notes <-> tokens
# ---------------------------------------------------------------------------
def read_phrase(path):
    """Read a one-line MIDI phrase as a list of (step, pitch, length)."""
    midi = mido.MidiFile(str(path))
    total = sum(msg.time for msg in midi.tracks[0])
    to_steps = PHRASE_STEPS / total
    notes, tick, on = [], 0, None
    for msg in midi.tracks[0]:
        tick += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            on = (tick, msg.note)
        elif msg.type in ("note_on", "note_off") and on and msg.note == on[1]:
            step = round(on[0] * to_steps)
            length = min(LENGTHS, key=lambda x: abs(x - (tick - on[0]) * to_steps))
            if step < PHRASE_STEPS and (not notes or step > notes[-1][0]):
                notes.append((step, on[1], length))
            on = None
    return notes


def notes_to_tokens(notes, shift=0):
    tokens = []
    for step, pitch, length in notes:
        tokens += [FIRST_POSITION + step, FIRST_PITCH + pitch + shift - LOWEST,
                   FIRST_LENGTH + LENGTHS.index(length)]
    return tokens


def tokens_to_notes(tokens):
    """The reverse of notes_to_tokens. An unfinished last note is dropped."""
    return [(tokens[i] - FIRST_POSITION, tokens[i + 1] - FIRST_PITCH + LOWEST,
             LENGTHS[tokens[i + 2] - FIRST_LENGTH])
            for i in range(0, len(tokens) - 2, 3)]


def encode(pair, shift=0):
    return ([START] + notes_to_tokens(pair.call, shift)
            + [ANSWER] + notes_to_tokens(pair.response, shift) + [END])


def fits(pair, shift):
    pitches = [p + shift for _, p, _ in pair.call + pair.response]
    return LOWEST <= min(pitches) and max(pitches) <= HIGHEST


def write_notes(path, phrases, program=0, tempo=500000):
    """Save phrases one after another as a MIDI file in 4/4."""
    per_step = 10                                   # ticks
    events = []
    for i, notes in enumerate(phrases):
        begin = i * PHRASE_STEPS
        stops = [n[0] for n in notes[1:]] + [PHRASE_STEPS]
        for (step, pitch, length), stop in zip(notes, stops):
            events.append((begin + step, 1, pitch))
            events.append((begin + min(step + length, stop), 0, pitch))
    events.sort()
    track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=tempo),
                            mido.Message("program_change", program=program)])
    now = 0
    for step, on, pitch in events:
        track.append(mido.Message("note_on" if on else "note_off", note=pitch,
                                  velocity=90 if on else 0,
                                  time=(step - now) * per_step))
        now = step
    track.append(mido.MetaMessage(
        "end_of_track", time=(len(phrases) * PHRASE_STEPS - now) * per_step))
    midi = mido.MidiFile(type=0, ticks_per_beat=STEPS_PER_BAR // 4 * per_step)
    midi.tracks.append(track)
    midi.save(str(path))


# ---------------------------------------------------------------------------
# 2. Load
# ---------------------------------------------------------------------------
def load_pairs(folder):
    folder = Path(folder)
    pairs = []
    with open(folder / "manifest.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            call = read_phrase(folder / row["call_midi_path"])
            response = read_phrase(folder / row["response_midi_path"])
            pair = Pair(row["file_id"], int(row["pair_index"]), int(row["line"]),
                        row["key"], row["chords"].split(), call, response)
            if call and response and fits(pair, 0):
                pairs.append(pair)
    return pairs


# ---------------------------------------------------------------------------
# 3. Split by song
# ---------------------------------------------------------------------------
def snippets(notes, size=5):
    """Every run of `size` notes, described by its intervals and rhythm."""
    found = set()
    for i in range(len(notes) - size + 1):
        run = notes[i:i + size]
        found.add(tuple((b[1] - a[1], b[0] - a[0]) for a, b in zip(run, run[1:])))
    return found


def read_titles(pairs, h5_dir):
    """Look up song titles in the Million Song Dataset files, where present."""
    import h5py

    titles = {}
    for file_id in {p.file_id for p in pairs}:
        msd_id = file_id.split("_")[0]
        path = Path(h5_dir, *msd_id[2:5], msd_id + ".h5")
        if not path.is_file():
            continue
        with h5py.File(path, "r") as f:
            title = f["metadata/songs"][0]["title"].decode("utf-8", "replace")
        # "Hound Dog (Live) [2003 Remaster]" and "Hound Dog" are the same song.
        title = re.sub(r"[\(\[].*", "", title.lower())
        title = re.sub(r"[^a-z0-9]", "", title)
        if title:
            titles[file_id] = title
    return titles


def group_versions(pairs, titles=None, shared=0.10):
    """
    Give every file a group number. Files are taken to be versions of the same
    song if they have the same title, or if they share at least 10% of the
    shorter one's snippets, whatever key they are in. Returns {file_id: group}.
    """
    titles = titles or {}
    songs = defaultdict(set)
    for p in pairs:
        songs[p.file_id] |= snippets(p.call) | snippets(p.response)
    group = {f: f for f in songs}

    def root(f):
        while group[f] != f:
            f = group[f]
        return f

    files = sorted(songs)
    for i, a in enumerate(files):
        for b in files[i + 1:]:
            smaller = min(len(songs[a]), len(songs[b]))
            common = len(songs[a] & songs[b])
            same_title = a in titles and titles[a] == titles.get(b)
            if same_title or (common >= 3 and common >= shared * smaller):
                group[root(b)] = root(a)
    roots = sorted({root(f) for f in files})
    return {f: roots.index(root(f)) for f in files}


def split_songs(pairs, titles=None, seed=0):
    """
    Return {file_id: "train" | "val" | "test"}, about 80/10/10 by pairs, with
    all versions of a song in the same part.

    A song may fill at most a quarter of the validation or test pairs. Songs
    with more, such as one that is there in eight versions, are used for
    training, so that no single song decides when training stops or how good
    the model looks.
    """
    group = group_versions(pairs, titles)
    size = Counter(group[p.file_id] for p in pairs)
    order = sorted(size)
    random.Random(seed).shuffle(order)
    target = 0.10 * len(pairs)
    part, filled = {}, {"val": 0, "test": 0}
    for g in order:
        name = min(filled, key=filled.get)
        if size[g] <= target / 4 and filled[name] + size[g] <= target * 1.1:
            part[g] = name
            filled[name] += size[g]
        else:
            part[g] = "train"
    return {f: part[g] for f, g in group.items()}
