"""Keyword rules for time questions, used by run_eval.py (start/end grounding, half-clip readouts), general.py
and infer.py:

    start/end    "Is the cap on the bottle at the end of the video?" -> ("last", "Is the cap on the bottle?"):
                 the question without its time phrase, asked about the last (or first) selected frame only
    first/last   "Which object did I pick up first?" -> "first"; strip_first_last drops the word
"""
import re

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


def strip_first_last(question):
    """"Which object did I pick up first? A) ..." -> "Which object did I pick up? A) ...";
    "What is the first hand gesture ...?" -> "What is the hand gesture ...?"."""
    q = re.sub(r"\s+(first|last)(?=[?,.])", "", question, flags=re.I)
    return re.sub(r"\b(first|last)\s+", "", q, flags=re.I)
