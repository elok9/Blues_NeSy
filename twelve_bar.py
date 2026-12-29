"""
twelve_bar.py

Finds 12-bar blues choruses in a MIDI file by listening to its harmony.

How it works:
    1. For every bar, add up how long each pitch class sounds (drums left out)
       and score how well each of the 12 possible chord roots fits.
    2. Slide a 12-bar template over the song in every key:

           bar   1    2     3   4   | 5   6    7   8 | 9     10    11  12
           chord I  I/IV    I   I   | IV IV/I  I   I | V/ii  V/IV  I   any

    3. A stretch of 12 bars is a chorus if enough bars fit, and if the bars
       that define the form (1, 5, 7, 9 and 11) clearly do.
    4. A song counts as a 12-bar blues if, at least once, one chorus is
       followed directly by another in the same key. A single lucky match, or
       matches with other sections in between, are not enough.
"""

import math
from collections import namedtuple

DRUM_CHANNEL = 9
KEY_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Chord roots allowed in each bar, in semitones above the key.
I, II, IV, V = 0, 2, 5, 7
FORM = [(I,), (I, IV), (I,), (I,),
        (IV,), (IV, I), (I,), (I,),
        (V, II), (V, IV), (I,), None]     # None: turnaround, anything goes

MIN_FIT = 0.90        # average fit over the 11 bars that are checked
MIN_MATCHES = 9       # bars (of those 11) whose best chord is an allowed one

Note = namedtuple("Note", "start end pitch velocity")
Voice = namedtuple("Voice", "track channel name program notes")
Chorus = namedtuple("Chorus", "start_bar key fit")


def read_voices(tracks):
    """
    Split a song into voices, one per track and channel, so that files which
    keep every instrument on one track are handled too. Drums are included and
    can be told apart by their channel.
    """
    voices = []
    for t, events in enumerate(tracks):
        name = next((m.name for _, m in events if m.type == "track_name"), "")
        notes, sounding, programs = {}, {}, {}
        for tick, msg in events:
            if msg.type == "program_change":
                programs.setdefault(msg.channel, []).append((tick, msg.program))
            elif msg.type == "note_on" and msg.velocity > 0:
                sounding.setdefault((msg.channel, msg.note), []).append(
                    (tick, msg.velocity))
            elif msg.type in ("note_on", "note_off"):
                begun = sounding.get((msg.channel, msg.note))
                if begun:
                    start, velocity = begun.pop(0)
                    if tick > start:
                        notes.setdefault(msg.channel, []).append(
                            Note(start, tick, msg.note, velocity))
        for channel, found in sorted(notes.items()):
            found.sort()
            # The instrument in use when the voice starts to play.
            program = 0
            for tick, value in programs.get(channel, []):
                if tick <= found[0].start:
                    program = value
            voices.append(Voice(t, channel, name.replace("\0", "").strip(),
                                program, found))
    return voices


def chord_scores(voices, ticks_per_bar, n_bars):
    """For each bar, return 12 root scores scaled so that the best one is 1."""
    chroma = [[0.0] * 12 for _ in range(n_bars)]
    bass = [[0.0] * 12 for _ in range(n_bars)]
    for voice in voices:
        if voice.channel == DRUM_CHANNEL:
            continue
        for note in voice.notes:
            bar = int(note.start // ticks_per_bar)
            while bar < n_bars and bar * ticks_per_bar < note.end:
                length = (min(note.end, (bar + 1) * ticks_per_bar)
                          - max(note.start, bar * ticks_per_bar))
                chroma[bar][note.pitch % 12] += length
                if note.pitch < 48:
                    bass[bar][note.pitch % 12] += length
                bar += 1

    scores = []
    for c, b in zip(chroma, bass):
        c_sum, b_sum = sum(c), sum(b)
        if not c_sum:
            scores.append(None)          # silent bar
            continue
        c = [x / c_sum for x in c]
        b = [x / b_sum for x in b] if b_sum else [0.0] * 12
        row = [c[r] + 0.8 * c[(r + 7) % 12]
               + 0.5 * max(c[(r + 4) % 12], c[(r + 3) % 12])
               + 0.2 * c[(r + 10) % 12]
               + 0.8 * b[r] + 0.2 * b[(r + 7) % 12]
               for r in range(12)]
        best = max(row)
        scores.append([x / best for x in row])
    return scores


def chorus_fit(scores, start, key):
    """Return the average fit of a chorus at this bar and key, or None."""
    total, matches = 0.0, 0
    for i, allowed in enumerate(FORM):
        if allowed is None:
            continue
        row = scores[start + i]
        if row is None:                  # stop-time bar: neither for nor against
            total += MIN_FIT
            continue
        fit = max(row[(key + a) % 12] for a in allowed)
        total += fit
        matches += fit == 1.0
    fit = total / 11
    if fit < MIN_FIT or matches < MIN_MATCHES:
        return None

    def is_better(bar, wanted, other):
        row = scores[start + bar - 1]
        return row is not None and (
            max(row[(key + w) % 12] for w in wanted) > row[(key + other) % 12])

    if not (is_better(1, (I,), IV) and is_better(5, (IV,), I)
            and is_better(7, (I,), IV) and is_better(9, (V, II), I)
            and is_better(9, (V, II), IV)
            and is_better(11, (I,), IV)):
        return None
    return fit


def find_choruses(voices, ticks_per_bar):
    """Return the choruses of a 12-bar blues in order, or [] if it is not one."""
    last = max((n.end for v in voices for n in v.notes), default=0)
    n_bars = math.ceil(last / ticks_per_bar)
    scores = chord_scores(voices, ticks_per_bar, n_bars)

    # Best set of choruses that do not overlap, counted up to each bar.
    best = [(0.0, None, None)] * (n_bars + 1)    # (total, chorus, previous bar)
    for end in range(1, n_bars + 1):
        best[end] = (best[end - 1][0], None, end - 1)
        start = end - 12
        if start < 0:
            continue
        for key in range(12):
            fit = chorus_fit(scores, start, key)
            if fit is not None and best[start][0] + fit > best[end][0]:
                best[end] = (best[start][0] + fit, Chorus(start, key, fit), start)

    choruses, bar = [], n_bars
    while bar:
        _, chorus, previous = best[bar]
        if chorus:
            choruses.append(chorus)
        bar = previous
    choruses.reverse()

    back_to_back = any(b.start_bar == a.start_bar + 12 and b.key == a.key
                       for a, b in zip(choruses, choruses[1:]))
    return choruses if back_to_back else []
