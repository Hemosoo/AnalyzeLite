"""Answer time questions with the model's per-frame recognition plus explicit time logic outside the model.

SmolVLM2-500M is close to order-blind (reversing the frames rarely changes its answer), but it recognises what
is in a single frame well. So for two common kinds of time question we ask it about frames one at a time and do
the "when" part ourselves:

    start/end    "Is the cap on the bottle at the end of the video?"
                 -> drop "at the end of the video" and ask the rest about the last selected frame only
                    (the first frame for "at the start" / "at the beginning")
    first/last   "Which object did I pick up first? A) wallet B) can."
                 -> in each selected frame, score every option as the answer to a recognition question
                    ("What object is the hand holding?"); remove each option's average over the clip, so an
                    object that is visible all the time doesn't win every frame; the option whose relative
                    score peaks earliest is "first", latest is "last"

Both are keyword rules on the question text. Other questions are left to the normal readouts.
"""
import re

import numpy as np

from questions import FORMS, LETTER_OPTS, options

START_END = re.compile(r",?\s*\b(?:at|in) the (start|beginning|end) of the video\b", re.I)
FIRST_LAST = re.compile(r"\b(first|last)\b", re.I)


def start_end(question):
    """('first' | 'last', question without the time phrase) or None."""
    m = START_END.search(question)
    if not m:
        return None
    return ("last" if m.group(1).lower() == "end" else "first"), question[: m.start()] + question[m.end() :]


def first_last(question):
    """'first' | 'last' for an ordering question, or None."""
    if START_END.search(question):
        return None
    m = FIRST_LAST.search(question)
    return m.group(1).lower() if m else None


def probe_question(question):
    """The per-frame recognition question for an ordering question."""
    gesture = re.search(r"gesture|thumbs?\b|sign\b|palm|finger", question, re.I)
    return "What hand gesture is the person making?" if gesture else "What object is the hand holding?"


def option_forms(question, choices):
    """Surface forms for each allowed answer, as possible answers to the probe question. For lettered options
    the option texts come from the question ("A) wallet B) can" -> "Wallet", "Can")."""
    m = LETTER_OPTS.search(question)
    if m:
        items = re.findall(r"[A-D]\) (.*?)(?= [A-D]\) |$)", m.group(1))
        out = []
        for t in items:
            key = t.split()[-1].lower()
            forms = [t[0].upper() + t[1:]] + [f for f in FORMS.get(key, []) if f.lower() != t.lower()]
            out.append(forms)
        return out
    return options(choices)


def order_from_scores(S, which, active=0.5):
    """S: (frames, options) log-probabilities. Returns the index of the option that is first/last, or None
    when there is no evidence of an order.

    Each option's relative presence is its probability in a frame minus its average over the clip. An option
    "happens" if its peak relative presence is at least `active` times the largest peak; among those, the one
    whose peak comes earliest is first and latest is last. An option that never stands out (an object that
    is never picked up) can't be first or last."""
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P = P / P.sum(axis=1, keepdims=True)  # distribution over options in each frame
    R = P - P.mean(axis=0, keepdims=True)  # relative to each option's average over the clip
    peak_t, peak_v = R.argmax(axis=0), R.max(axis=0)
    if peak_v.max() <= 0:
        return None
    cands = [o for o in range(S.shape[1]) if peak_v[o] >= active * peak_v.max()]
    if len(cands) > 1 and len({int(peak_t[o]) for o in cands}) == 1:
        return None  # they all peak in the same frame
    key = lambda o: (peak_t[o], -peak_v[o])
    return int(min(cands, key=key) if which == "first" else max(cands, key=lambda o: (peak_t[o], peak_v[o])))
