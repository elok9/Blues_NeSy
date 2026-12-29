"""
lstm_model.py

The neural part of the project: an LSTM that reads a call and writes a
response, one token at a time. It knows nothing about keys, chords or the
blues; whatever it does with them it has picked up from the examples.
"""

import torch
from torch import nn

from melody_data import (ANSWER, END, FIRST_LENGTH, FIRST_PITCH, FIRST_POSITION,
                         LOWEST, PAD, PHRASE_STEPS, START, VOCAB_SIZE, notes_to_tokens,
                         tokens_to_notes)


class ResponseLSTM(nn.Module):
    def __init__(self, embedding=128, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.settings = dict(embedding=embedding, hidden=hidden, layers=layers,
                             dropout=dropout)
        self.embed = nn.Embedding(VOCAB_SIZE, embedding, padding_idx=PAD)
        self.lstm = nn.LSTM(embedding, hidden, layers, dropout=dropout,
                            batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, VOCAB_SIZE)

    def forward(self, tokens, state=None):
        x, state = self.lstm(self.dropout(self.embed(tokens)), state)
        return self.out(self.dropout(x)), state


def save_model(model, path):
    torch.save({"settings": model.settings, "weights": model.state_dict()}, path)


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = ResponseLSTM(**saved["settings"])
    model.load_state_dict(saved["weights"])
    return model.eval()


def allowed_tokens(kind, last_step):
    """
    The tokens that make a readable note: a start after the last one, then a
    pitch, then a length. This is spelling, not a musical rule.
    """
    mask = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    if kind == "position":
        mask[FIRST_POSITION + last_step + 1:FIRST_POSITION + PHRASE_STEPS] = True
        mask[END] = last_step >= 0          # at least one note
    elif kind == "pitch":
        mask[FIRST_PITCH:FIRST_LENGTH] = True
    else:
        mask[FIRST_LENGTH:] = True
    return mask


@torch.no_grad()
def generate_response(model, call, temperature=1.0, generator=None, steering=None):
    """
    Return a new response, as a list of notes, to a call. `steering` holds the
    symbolic rules (see blues_rules.py); without it the network is on its own.
    """
    model.eval()
    prompt = torch.tensor([[START] + notes_to_tokens(call) + [ANSWER]])
    logits, state = model(prompt)
    written, last_step, last_pitch = [], -1, None
    while True:
        kind = ("position", "pitch", "length")[len(written) % 3]
        scores = logits[0, -1] / temperature
        scores[~allowed_tokens(kind, last_step)] = -torch.inf
        if steering:
            scores = steering.adjust(kind, scores, last_step, last_pitch)
        token = torch.multinomial(scores.softmax(0), 1, generator=generator).item()
        if token == END:
            return tokens_to_notes(written)
        written.append(token)
        if kind == "position":
            last_step = token - FIRST_POSITION
        elif kind == "pitch":
            last_pitch = token - FIRST_PITCH + LOWEST
        logits, state = model(torch.tensor([[token]]), state)
