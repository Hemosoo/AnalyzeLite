"""Generate ground-truth questions for new clips from a one-line description of each, in the same format and with
the same bias controls as questions.csv (both option orders, absent and untouched distractors).

    uv run make_questions.py heldout/clips.csv heldout/questions.csv

heldout/clips.csv columns (| separates items, in the order they happen):
    clip      file name in the clips folder
    kind      pick | put | gesture | state | count
    events    pick: objects picked up, in order ("mug|keys")
              put: objects put down into the scene, in order ("orange|banana")
              gesture: gestures in order ("thumbs up|open palm")
              state: "<object>|<start state>|<end state>|<question about the state>|<verb for the change>",
                     e.g. "laptop|open|closed|Is the laptop open?|close" (the state question must be true at the start)
              count: "<things>|<start count>|<end count>|<where>", e.g. "coins|1|3|on the table"
    still     objects visible but never touched (pick, put), or "" for the other kinds
A clip may have several rows (e.g. one put and one pick row); repeated questions are kept once.
    absent    an object that is not in the clip
"""
import argparse
import csv

ANSWER = "Answer yes or no."
LETTER = "Answer with the letter."
NUMBER = "Answer with a number."
WORDS = {"thumbs up": "up", "thumbs down": "down", "peace sign": "peace", "open palm": "palm"}


def yn(q, truth):
    q = q if q.endswith("?") else q + "?"
    return (q + " " + ANSWER, "yes|no", "yes" if truth else "no")


def letters(stem, options, truth, suffix=LETTER):
    """Two rows: the options in the given order and reversed. `truth` is the correct option text."""
    rows = []
    for opts in (options, options[::-1]):
        text = " ".join(f"{'ABCD'[i]}) {o}" for i, o in enumerate(opts))
        rows.append((f"{stem} {text}. {suffix}", "|".join("abcd"[: len(opts)]), "abcd"[opts.index(truth)]))
    return rows


def a_(o):
    return "an" if o[0] in "aeiou" else "a"


def there(o):
    return f"Are there {o} in the video?" if o.endswith("s") and not o.endswith("ss") else f"Is there {a_(o)} {o} in the video?"


def key(name):
    return WORDS.get(name, name.split()[-1])


def pick(c):
    objs, still = c["events"].split("|"), [s for s in c["still"].split("|") if s]
    rows = [("presence",) + yn(there(o)[:-1], True) for o in objs + still[:1]]
    rows += [("presence",) + yn(there(c["absent"])[:-1], False)]
    rows += [("action",) + yn(f"Did I pick up the {o}?", True) for o in objs]
    rows += [("action",) + yn(f"Did I pick up the {s}?", False) for s in still + [c["absent"]]]
    rows += [("count", f"How many objects did I pick up? {NUMBER}", "1|2|3", str(len(objs)))]
    if len(objs) >= 2:
        first, last = objs[0], objs[-1]
        pair = [objs[0], objs[1]]
        rows += [("order_letter",) + r for r in letters("Which object did I pick up first?", pair, first)]
        a, b = pair
        for x, y in ((a, b), (b, a)):
            rows.append(("order_named", f"Which object did I pick up first, the {x} or the {y}?", f"{key(x)}|{key(y)}", key(first)))
        ch = "|".join(key(o) for o in pair)
        ch_last = "|".join(key(o) for o in objs[-2:])  # the answer must be among the choices (3+ objects)
        rows += [("order_open", f"What object did I pick up first? Answer in a few words.", ch, key(first)),
                 ("order_open", f"What object did I pick up last? Answer in a few words.", ch_last, key(last))]
    return rows


def put(c):
    """Objects put into the scene (e.g. into the fridge), in order; `still` objects are there all along."""
    objs, still = c["events"].split("|"), [s for s in c["still"].split("|") if s]
    on = lambda o: f"Are there {o} on the shelf" if o.endswith("s") and not o.endswith("ss") else f"Is there {a_(o)} {o} on the shelf"
    rows = [("presence",) + yn(there(o)[:-1], True) for o in objs + still[:1]]
    rows += [("presence",) + yn(there(c["absent"])[:-1], False)]
    rows += [("action",) + yn(f"Did I put the {o} in the fridge?", True) for o in objs]
    rows += [("action",) + yn(f"Did I put the {s} in the fridge?", False) for s in still + [c["absent"]]]
    rows += [("count", f"How many things did I put in the fridge? {NUMBER}", "1|2|3|4", str(len(objs)))]
    rows += [("start_end",) + yn(f"{on(objs[0])} at the start of the video?", False),
             ("start_end",) + yn(f"{on(objs[0])} at the end of the video?", True)]
    if len(objs) >= 2:
        first, last, pair = objs[0], objs[-1], objs[:2]
        rows += [("order_letter",) + r for r in letters("What did I put in the fridge first?", pair, first)]
        for x, y in ((pair[0], pair[1]), (pair[1], pair[0])):
            rows.append(("order_named", f"What did I put in the fridge first, the {x} or the {y}?", f"{key(x)}|{key(y)}", key(first)))
        rows += [("order_open", "What did I put in the fridge first? Answer in a few words.", "|".join(key(o) for o in pair), key(first)),
                 ("order_open", "What did I put in the fridge last? Answer in a few words.", "|".join(key(o) for o in objs[-2:]), key(last))]
    return rows


def gesture(c):
    gs = c["events"].split("|")
    others = [g for g in ["thumbs up", "thumbs down", "peace sign", "open palm"] if g not in gs]
    rows = [("action",) + yn(f"Does the person show a {g}?", True) for g in gs]
    rows += [("action",) + yn(f"Does the person show a {g}?", False) for g in others[:2]]
    rows += [("action",) + yn("Does the person clap their hands?", False)]
    rows += [("count", f"How many different hand gestures does the person make? {NUMBER}", "0|1|2|3|4|5|6", str(len(gs)))]
    if len(gs) >= 2:
        opts = gs[:4]
        rows += [("order_letter",) + r for r in letters("Which gesture does the person make first?", opts, gs[0])]
        rows += [("order_letter",) + r for r in letters("Which gesture does the person make last?", opts, gs[-1])]
        ch = "|".join(key(g) for g in opts)
        rows += [("order_open", "What is the first hand gesture the person makes? Answer in two words.", ch, key(gs[0])),
                 ("order_open", "What is the last hand gesture the person makes? Answer in two words.", ch, key(gs[-1]))]
    return rows


def state(c):
    obj, start, end, q, verb = c["events"].split("|")
    stem = q.rstrip("?")
    rows = [("presence",) + yn(f"Is there {a_(obj)} {obj} in the video?", True),
            ("presence",) + yn(there(c["absent"]), False),
            ("start_end",) + yn(f"{stem} at the start of the video?", True),
            ("start_end",) + yn(f"{stem} at the end of the video?", False)]
    rows += [("order_letter",) + r for r in letters(f"What happens to the {obj}? It goes from", [f"{start} to {end}", f"{end} to {start}"], f"{start} to {end}")]
    return rows


def count(c):
    things, a, b, where = c["events"].split("|")
    a, b = int(a), int(b)
    up = b > a
    ch = "0|1|2|3|4|5|6"
    rows = [("presence",) + yn(there(c["absent"]), False),
            ("start_end", f"How many {things} are {where} at the start of the video? {NUMBER}", ch, str(a)),
            ("start_end", f"How many {things} are {where} at the end of the video? {NUMBER}", ch, str(b)),
            ("action",) + yn(f"Are {things} added?", up), ("action",) + yn(f"Are {things} removed?", not up)]
    for x, y in (("up", "down"), ("down", "up")):
        rows.append(("order_named", f"Does the number of {things} {where} go {x} or {y}? Answer {x} or {y}.", f"{x}|{y}", "up" if up else "down"))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("clips_csv")
    p.add_argument("out_csv")
    args = p.parse_args()
    out = []
    with open(args.clips_csv) as f:
        for c in csv.DictReader(f):
            for t, q, ch, a in {"pick": pick, "put": put, "gesture": gesture, "state": state, "count": count}[c["kind"]](c):
                if not any(r["clip"] == c["clip"] and r["question"] == q for r in out):
                    out.append({"clip": c["clip"], "type": t, "question": q, "choices": ch, "answer": a})
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip", "type", "question", "choices", "answer"])
        w.writeheader()
        w.writerows(out)
    yes = sum(r["answer"] == "yes" for r in out)
    no = sum(r["answer"] == "no" for r in out)
    print(f"{len(out)} questions for {len({r['clip'] for r in out})} clips; yes/no balance {yes} yes, {no} no")


if __name__ == "__main__":
    main()
