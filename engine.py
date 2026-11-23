"""SmolVLM2 inference with reuse across questions about the same frames, plus closed-set answer scoring.

Two kinds of reuse, neither of which changes any output:
    vision features  each frame is encoded once and cached under a key (clip, frame index, view)
    prompt prefix    the frames come before the question in the prompt, so the language model's key/value
                     cache for that shared prefix is kept and only the new question tokens are run

Readouts on one prompt (see `Engine.answer`):
    generate   greedy decoding of up to 64 tokens, as in the baseline; scored by keyword matching
    choice     the allowed answer with the highest log-probability under the model (no free text)
"""
import copy
import threading
import time

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.video_utils import VideoMetadata

MODEL = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def default_device():
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def patch_mps_isin():
    """MPS before macOS 14 rejects torch.isin on integer tensors, which generate() uses."""
    _isin = torch.isin
    torch.isin = lambda e, t, **kw: (
        (e.unsqueeze(-1) == torch.as_tensor(t, device=e.device).reshape(-1)).any(-1)
        if e.device.type == "mps" and not e.is_floating_point()
        else _isin(e, t, **kw)
    )


class Memory:
    """Peak accelerator memory during a block (MPS has no peak counter, so poll every 5 ms).
    On CPU it reports the process's peak resident set size instead."""

    def __init__(self, device):
        self.device, self.peak = device, 0.0

    def __enter__(self):
        if self.device == "mps":
            self._done = threading.Event()
            self.peak = torch.mps.current_allocated_memory()

            def watch():
                while not self._done.wait(0.005):
                    self.peak = max(self.peak, torch.mps.current_allocated_memory())

            self._t = threading.Thread(target=watch)
            self._t.start()
        return self

    def __exit__(self, *exc):
        if self.device == "mps":
            self._done.set()
            self._t.join()
        else:
            import resource

            self.peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux reports KiB
        self.gb = self.peak / 2**30


def metadata(fps, total, indices):
    return VideoMetadata(total_num_frames=total, fps=fps, duration=total / fps, frames_indices=list(indices))


class Engine:
    def __init__(self, model_id=MODEL, device=None, dtype=torch.float32, cache_prefix=True):
        self.device = device or default_device()
        if self.device == "mps":
            patch_mps_isin()
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(self.device).eval()
        self.tok = self.processor.tokenizer
        eos = self.model.generation_config.eos_token_id
        self.stop = set(eos if isinstance(eos, list) else [eos])
        self.features = {}  # frame key -> (64, hidden) features
        self.cache_prefix = cache_prefix
        self._prefix = {}  # feature key tuple -> (token ids, KV cache after those ids); the last few frame sets

    # ------------------------------------------------------------ inputs

    def inputs(self, frames, meta, question):
        """Token ids and pixel values for one question about frames (k, H, W, 3) uint8, exactly as the
        processor builds them for the baseline."""
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        out = self.processor(text=prompt, videos=[[frames]], video_metadata=[meta], return_tensors="pt")
        return out["input_ids"], out["pixel_values"]

    @torch.no_grad()
    def encode(self, pixel_values, keys=None):
        """(1, k, 3, H, W) -> (k*64, hidden). Frames are encoded one at a time (flat memory) and cached by key."""
        feats = []
        for j in range(pixel_values.shape[1]):
            key = keys[j] if keys else None
            if key is None or key not in self.features:
                px = pixel_values[:, j : j + 1].to(self.device, self.dtype)
                f = self.model.model.get_image_features(px, return_dict=True).pooler_output[0]
                if key is None:
                    feats.append(f)
                    continue
                self.features[key] = f
            feats.append(self.features[key])
        return torch.cat(feats)

    # ------------------------------------------------------------ forward passes

    @torch.no_grad()
    def _run(self, ids, feats=None, cache=None):
        """Run token ids (1, n) on top of `cache`; image features fill the image tokens among them."""
        mm = None
        if feats is not None:
            from transformers.modeling_outputs import BaseModelOutputWithPooling

            mm = {"image": BaseModelOutputWithPooling(pooler_output=[feats])}
        out = self.model(
            input_ids=ids.to(self.device), mm_encoder_outputs=mm, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        return out.logits[0, -1].float(), out.past_key_values

    def prompt_state(self, ids, feats, feat_key):
        """Logits for the first answer token and the KV cache after the whole prompt.

        If the previous call used the same frames, the shared prefix (everything up to where the token ids
        first differ, i.e. the frames) is taken from its cache and only the rest is run."""
        img = self.model.config.image_token_id
        last_img = int((ids[0] == img).nonzero().max()) + 1 if (ids[0] == img).any() else 0
        p = self._prefix.get(feat_key) if self.cache_prefix and feat_key else None
        if p is not None:
            n = min(len(p[0]), ids.shape[1] - 1)
            lcp = int(np.argmin(np.append(p[0][:n] == ids[0, :n].numpy(), False)))
            if lcp >= last_img:
                cache = copy.deepcopy(p[1])
                cache.crop(lcp - cache.get_seq_length())  # negative: number of tokens to drop
                return self._run(ids[:, lcp:], None, cache)
        logits, cache = self._run(ids, feats, None)
        if self.cache_prefix and feat_key:
            if len(self._prefix) >= 4:
                self._prefix.pop(next(iter(self._prefix)))
            self._prefix[feat_key] = (ids[0].numpy(), copy.deepcopy(cache))
        return logits, cache

    def greedy(self, logits, cache, max_new_tokens=64):
        out = []
        for _ in range(max_new_tokens):
            t = int(logits.argmax())
            if t in self.stop:
                break
            out.append(t)
            logits, cache = self._run(torch.tensor([[t]]), None, cache)
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def logprob(self, logits, cache, text):
        """Log-probability of the answer continuing with `text` (a leading space is added, as the model
        writes "Assistant: Yes.")."""
        ids = self.tok.encode(" " + text, add_special_tokens=False)
        lp = torch.log_softmax(logits, -1)[ids[0]].item()
        if len(ids) > 1:
            out = self.model(
                input_ids=torch.tensor([ids[:-1]], device=self.device),
                past_key_values=copy.deepcopy(cache),
                use_cache=True,
            )
            lps = torch.log_softmax(out.logits[0].float(), -1)
            lp += sum(lps[i, ids[i + 1]].item() for i in range(len(ids) - 1))
        return lp

    def score(self, logits, cache, options):
        """options: list of lists of surface forms. Returns the best log-probability for each option."""
        return np.array([max(self.logprob(logits, cache, f) for f in forms) for forms in options])

    # ------------------------------------------------------------ one question

    def answer(self, frames, meta, question, keys=None, options=None, generate=True):
        """Ask one question. Returns dict(output, scores, timing). `keys` (one per frame) enable caching."""
        t0 = time.perf_counter()
        ids, px = self.inputs(frames, meta, question)
        feats = self.encode(px, keys)
        t1 = time.perf_counter()
        logits, cache = self.prompt_state(ids, feats, tuple(keys) if keys else None)
        t2 = time.perf_counter()
        res = {"encode_s": t1 - t0, "prefill_s": t2 - t1}
        if options is not None:
            res["scores"] = self.score(logits, cache, options)
        if generate:
            res["output"] = self.greedy(logits, cache)
        res["answer_s"] = time.perf_counter() - t0
        return res
