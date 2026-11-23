"""Question helpers: surface forms of the allowed answers, letter-option permutation, and the keyword rule that
decides whether a question is about the direction of time (so playing the clip backwards flips its answer).

Nothing here reads the ground truth or the question type column; it uses only the question text and its list
of allowed answers, which an app would also have.
"""
import re

NUMBER_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six"]

# How the model might phrase each answer keyword. The score of an option is its best surface form.
FORMS = {
    "yes": ["Yes"],
    "no": ["No"],
    "wallet": ["Wallet", "The wallet"],
    "can": ["Can", "The can"],
    "bottle": ["Water bottle", "The water bottle", "Bottle"],
    "up": ["Up", "Thumbs up"],
    "down": ["Down", "Thumbs down"],
    "peace": ["Peace sign"],
    "palm": ["Open palm"],
    "open": ["Open"],
    "close": ["Close"],
}


def surface_forms(choice):
    if re.fullmatch(r"[a-d]", choice):
        return [choice.upper()]
    if choice.isdigit():
        return [choice, NUMBER_WORDS[int(choice)]] if int(choice) < len(NUMBER_WORDS) else [choice]
    return FORMS.get(choice, [choice.capitalize()])


def options(choices):
    """'yes|no' -> [['Yes'], ['No']]"""
    return [surface_forms(c) for c in choices.split("|")]


LETTER_OPTS = re.compile(r"((?:[A-D]\) [^.]*?)(?: [A-D]\) [^.]*?)+)\.")


def letter_permutations(question):
    """For a lettered multiple-choice question, return [(question text, perm)] for every cyclic shift of the
    options, where perm[j] is the original option index shown as letter j. Returns [] for other questions."""
    m = LETTER_OPTS.search(question)
    if not m:
        return []
    items = re.findall(r"[A-D]\) (.*?)(?= [A-D]\) |$)", m.group(1))
    n = len(items)
    out = []
    for shift in range(n):
        perm = [(j + shift) % n for j in range(n)]
        text = " ".join(f"{'ABCD'[j]}) {items[perm[j]]}" for j in range(n))
        out.append((question[: m.start(1)] + text + question[m.end(1) :], perm))
    return out


TIME_DIRECTION = re.compile(
    r"\b(first|last|start|end|beginning|before|after|then|change|goes|go up|go down|counting|"
    r"up or down|down or up|open or close|close or open|added|removed|took .* off|put .* on)\b",
    re.I,
)


def is_time_directional(question):
    """True if reversing the clip should flip the answer, e.g. "first" <-> "last", "start" <-> "end",
    "added" <-> "removed". A keyword rule, so it only covers phrasings like the ones in questions.csv."""
    return bool(TIME_DIRECTION.search(question))
