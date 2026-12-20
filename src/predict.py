"""Inference: for every chat get P(NONE) and the best non-NONE answer.

At the first generated position we record the probability that the answer does not start
like a price (in practice: the ``NONE`` token), then allow only price-start tokens and
decode greedily. So every chat gets a price candidate plus a confidence, and the
final NONE / price decision is made by a per-vertical threshold on P(NONE) tuned on val
(see metric.tune_thresholds). Greedy argmax corresponds to a threshold of about 0.5.
"""
from __future__ import annotations

import time

import pandas as pd
import torch
from transformers import LogitsProcessor, LogitsProcessorList

from .data import NONE, end_token_id
from .model import device
from .train import make_batches


SURE_NONE = 0.985      # must stay above the threshold grid in metric.tune_thresholds (max 0.98)


def price_start_mask(tok) -> torch.Tensor:
    """Boolean mask over the vocabulary: tokens a price answer may start with.

    Every train/val target starts with a digit or a Cyrillic letter, never with whitespace,
    Latin letters or punctuation. Early tests showed that banning just the "NONE" token is
    not enough (the model then writes "NO"+"NE", "none", "**NONE**" or "\n"+"NONE"), so at the
    first answer position only digit/Cyrillic-initial tokens are allowed and everything else
    counts as "no price": P(NONE) = 1 - P(allowed).
    """
    allowed = torch.zeros(len(tok), dtype=torch.bool)
    for i in range(len(tok)):
        s = tok.decode([i])
        if s and (s[0].isdigit() or "\u0400" <= s[0] <= "\u04ff"):
            allowed[i] = True
    if getattr(tok, "bare_space_id", None) is not None:
        allowed[tok.bare_space_id] = True
    return allowed


class NoneAtFirstStep(LogitsProcessor):
    """First answer position: record P(no price), then allow only price-start tokens.

    Also accumulates the log-probability of the greedy answer step by step, so generate()
    does not have to keep the full-vocabulary scores of every step in GPU memory.

    With ``buyers`` (one text per row) only continuations that occur literally in the buyer's
    messages are allowed. Without it the model sometimes slipped into Chinese ("пять五") or
    misspelled the price, and a confident answer was lost.
    """
    TOP_K = 64

    def __init__(self, allowed: torch.Tensor, prompt_len: int, eos: int, buyers=None,
                 decode=None):
        self.allowed, self.prompt_len, self.eos = allowed, prompt_len, eos
        self.buyers, self.decode = buyers, decode
        self.p_none = self.logprob = self.alive = None

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] == self.prompt_len:
            allowed = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
            n = min(allowed.numel(), self.allowed.numel())
            allowed[:n] = self.allowed[:n].to(scores.device)
            probs = torch.softmax(scores.float(), -1)
            self.p_none = (1.0 - probs[:, allowed].sum(-1)).clamp(0, 1)
            scores = scores.masked_fill(~allowed, -float("inf"))
            # Hopeless chats (above every tunable threshold): end at once, candidate = NONE.
            # Otherwise they ramble to max_new_tokens and slow down their whole batch.
            sure = self.p_none > SURE_NONE
            scores[sure] = -float("inf")
            scores[sure, self.eos] = 0.0
            self.logprob = torch.zeros_like(self.p_none)
            self.alive = torch.ones_like(self.p_none, dtype=torch.bool)
        else:
            self.alive = self.alive & (input_ids[:, -1] != self.eos)
        if self.buyers is not None:
            return self._constrained(input_ids, scores)
        step = torch.log_softmax(scores.float(), -1).max(-1).values     # greedy token
        self.logprob = self.logprob + step * self.alive
        return scores

    def _constrained(self, input_ids, scores):
        logp, idx = torch.log_softmax(scores.float(), -1).topk(min(self.TOP_K, scores.shape[-1]))
        prefixes, alive = input_ids[:, self.prompt_len:].tolist(), self.alive.tolist()
        choice, gain = [], []
        for r, (lps, toks) in enumerate(zip(logp.tolist(), idx.tolist())):
            tok, lp = self.eos, 0.0         # nothing fits: stop here
            if alive[r]:
                for t, l in zip(toks, lps):
                    if l != -float("inf") and self._fits(prefixes[r], t, self.buyers[r]):
                        tok, lp = t, l
                        break
            choice.append(tok)
            gain.append(lp)
        self.logprob = self.logprob + torch.tensor(gain, device=scores.device)
        out = torch.full_like(scores, -float("inf"))
        out[torch.arange(len(choice)), torch.tensor(choice, device=scores.device)] = 0.0
        return out

    def _fits(self, prefix: list[int], t: int, buyer: str) -> bool:
        if t == self.eos:       # an empty answer may not end, except for a sure NONE at step one
            return not prefix or bool(self.decode(prefix).strip())
        text = self.decode(prefix + [t])
        # a symbol may be split into several byte tokens: judge the finished part only
        whole = text.rstrip("\ufffd")
        return whole in buyer and (bool(whole) or text == "" and not prefix)


def clean_answer(text: str) -> str:
    text = text.strip()
    while text.endswith("?"):
        text = text[:-1].rstrip()
    if not text or text.upper() == NONE:
        return NONE
    return text


def _generate(model, seqs: list[list[int]], allowed, eos: int, pad: int, cfg,
              buyers=None, decode=None) -> list[tuple]:
    """Greedy answers for one batch: (token ids, P(NONE), log-prob). Halves the batch on OOM."""
    L, dev = max(map(len, seqs)), device()
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, L - len(s):] = torch.tensor(s)
        att[r, L - len(s):] = 1
    proc = NoneAtFirstStep(allowed, L, eos, buyers, decode)
    try:
        out = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                             max_new_tokens=cfg.max_new_tokens, do_sample=False,
                             logits_processor=LogitsProcessorList([proc]),
                             eos_token_id=eos, pad_token_id=pad)
        gen = out[:, L:].tolist()
        gen = [g[:g.index(eos)] if eos in g else g for g in gen]
        return list(zip(gen, proc.p_none.tolist(), proc.logprob.tolist()))
    except torch.OutOfMemoryError:
        if len(seqs) == 1:
            raise
    # outside the except block, so the failed attempt's tensors are already released
    del proc
    torch.cuda.empty_cache()
    print(f"  OOM on a batch of {len(seqs)}, splitting", flush=True)
    h = len(seqs) // 2
    b1, b2 = (buyers[:h], buyers[h:]) if buyers is not None else (None, None)
    return (_generate(model, seqs[:h], allowed, eos, pad, cfg, b1, decode)
            + _generate(model, seqs[h:], allowed, eos, pad, cfg, b2, decode))


@torch.no_grad()
def predict(model, tok, examples: list[dict], cfg) -> pd.DataFrame:
    allowed = price_start_mask(tok)
    print(f"[predict] {int(allowed.sum())} of {len(allowed)} tokens may start a price", flush=True)
    eos, pad = end_token_id(tok), tok.pad_token_id
    lengths = [len(e["prompt_ids"]) for e in examples]
    batches = make_batches(lengths, cfg.infer_batch_tokens, cfg.infer_max_batch_size, seed=0)
    batches.sort(key=lambda b: -max(lengths[i] for i in b))   # longest first: OOM shows early
    rows, t0, done = [], time.time(), 0
    for bi, b in enumerate(batches):
        ex = [examples[i] for i in b]
        buyers = [e["buyer"] for e in ex] if cfg.constrain_to_buyer else None
        res = _generate(model, [e["prompt_ids"] for e in ex], allowed, eos, pad, cfg, buyers,
                        lambda ids: tok.decode(ids, skip_special_tokens=True))
        for e, (seq, p_none, lp) in zip(ex, res):
            rows.append({"chat_id": e["chat_id"], "vertical": e["vertical"],
                         "cand": clean_answer(tok.decode(seq, skip_special_tokens=True)),
                         "p_none": p_none, "cand_logprob": lp})
        done += len(b)
        if (bi + 1) % 20 == 0 or bi + 1 == len(batches):
            print(f"[predict] {done}/{len(examples)} chats, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)
