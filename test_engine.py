"""Check that the cached engine gives the same answers as plain model.generate (loads the model).

    uv run python test_engine.py path/to/clip.mov
"""
import sys

import numpy as np
import torch

import frames as F
from engine import Engine, metadata

path = sys.argv[1]
eng = Engine()
total, fps = F.probe(path)
idx = F.uniform(total, 4)
fr, got = F.read_frames(path, idx)
meta = metadata(fps, total, got)
keys = [("clip", i, "squash") for i in got]
qs = ["Is there a can in the video? Answer yes or no.", "Which object did I pick up first? A) wallet B) can. Answer with the letter.",
      "Describe what the hand does."]

for q in qs:
    ids, px = eng.inputs(fr, meta, q)
    with torch.no_grad():
        ref = eng.model.generate(input_ids=ids.to(eng.device), pixel_values=px.to(eng.device, eng.dtype),
                                 do_sample=False, max_new_tokens=64)
    ref = eng.tok.decode(ref[0, ids.shape[1]:], skip_special_tokens=True).strip()
    cold = Engine.answer(eng, fr, meta, q, keys=None, options=[["Yes"], ["No"]])
    warm = eng.answer(fr, meta, q, keys=keys, options=[["Yes"], ["No"]])  # second and third use the prefix cache
    print(repr(ref), repr(cold["output"]), repr(warm["output"]), cold["scores"], warm["scores"])
    assert ref == cold["output"] == warm["output"], "outputs differ"
    assert np.allclose(cold["scores"], warm["scores"], atol=1e-3), "scores differ"

# the leading-space convention: " Yes" should be far likelier than "Yes" as the first answer token
ids, px = eng.inputs(fr, meta, qs[0])
logits, _, _ = eng.prompt_state(ids, eng.encode(px), None)
lp = torch.log_softmax(logits, -1)
for t in [" Yes", "Yes", " No", "No"]:
    print(repr(t), round(lp[eng.tok.encode(t, add_special_tokens=False)[0]].item(), 2))
print("ok")
