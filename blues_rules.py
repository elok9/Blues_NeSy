"""
blues_rules.py

The symbolic part of the project: musical rules that steer the network while it
writes, with a dial for how strongly.

Every time the network is about to choose a token, each rule gives every option
a score between 0 (breaks the rule) and 1 (follows it). The choice is then made
from

    network score  +  strength * (sum of the rule scores)

so at strength 0 the network is left alone, and each step up multiplies the
odds of a rule-following option by the same factor. The network itself is never
retrained, which keeps the neural and the symbolic part separate.

The rules:
    chord   the pitch belongs to the chord of that bar
    scale   the pitch belongs to the blues or mixolydian scale of the key
    leap    the pitch is at most a fifth away from the note before it
    echo    the note starts where the call also had a note, so that the answer
            picks up the rhythm of the call
"""

import torch

from melody_data import (FIRST_LENGTH, FIRST_PITCH, FIRST_POSITION, LOWEST,
                         PHRASE_STEPS, STEPS_PER_BAR)

KEYS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
ROOTS = {"I": 0, "ii": 2, "IV": 5, "V": 7}     # semitones above the key
DOMINANT_7TH = (0, 4, 7, 10)
BLUES_NOTES = {0, 2, 3, 4, 5, 6, 7, 9, 10}     # blues and mixolydian scales
LARGEST_LEAP = 7
RULES = ("chord", "scale", "leap", "echo")


def follows_chord(pitch, step, key, chords):
    """True, False, or None if no chord is known. `chords` has one per bar."""
    chord = chords[step // STEPS_PER_BAR]
    if chord not in ROOTS:
        return None
    return (pitch - key - ROOTS[chord]) % 12 in DOMINANT_7TH


def follows_scale(pitch, key):
    return (pitch - key) % 12 in BLUES_NOTES


def follows_leap(pitch, previous):
    return abs(pitch - previous) <= LARGEST_LEAP


def follows_echo(step, call):
    """Starts within a 48th of a bar of the same place in the call."""
    return any(abs(step - s) <= 1 for s, _, _ in call)


class Steering:
    """The rules for one response, ready to adjust the network's scores."""

    def __init__(self, pair, strength, rules=RULES):
        self.strength = strength
        self.rules = rules
        self.call = pair.call
        self.key = KEYS.index(pair.key)
        self.chords = pair.chords[2:]           # the response's two bars
        self.pitches = range(LOWEST, LOWEST + FIRST_LENGTH - FIRST_PITCH)

    def adjust(self, kind, scores, step, previous_pitch):
        """
        Return new scores for the next token. `step` is where the current note
        starts, `previous_pitch` the note before it (or None).
        """
        if not self.strength:
            return scores
        scores = scores.clone()
        if kind == "pitch":
            bonus = torch.tensor([self._pitch(p, step, previous_pitch)
                                  for p in self.pitches])
            scores[FIRST_PITCH:FIRST_LENGTH] += self.strength * bonus
        elif kind == "position" and "echo" in self.rules:
            part = slice(FIRST_POSITION, FIRST_POSITION + PHRASE_STEPS)
            before = scores[part].logsumexp(0)
            if before > -torch.inf:
                scores[part] += self.strength * torch.tensor(
                    [float(follows_echo(s, self.call)) for s in range(PHRASE_STEPS)])
                # Leave the choice between another note and stopping as it was.
                scores[part] += before - scores[part].logsumexp(0)
        return scores

    def _pitch(self, pitch, step, previous):
        total = 0.0
        if "chord" in self.rules:
            total += bool(follows_chord(pitch, step, self.key, self.chords))
        if "scale" in self.rules:
            total += follows_scale(pitch, self.key)
        if "leap" in self.rules and previous is not None:
            total += follows_leap(pitch, previous)
        return total
