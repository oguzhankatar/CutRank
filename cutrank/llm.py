"""Exact value tensors of language-model predictions with words as players.

For a text with ``n`` word players and a coalition ``S`` the model sees the text with the words outside
``S`` deleted (punctuation is kept), and the value is the log-odds between two answer sets at the first
answer token,

    v(S) = log sum_{a in positive} p(a | S) - log sum_{a in negative} p(a | S).

All ``2**n`` coalitions are evaluated, so the tensor is exact up to floating-point noise; ``n <= 16`` is
practical on one GPU. Requires ``torch`` and ``transformers`` (``pip install cutrank[llm]``).
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["Text", "split_words", "coalition_texts", "answer_token_ids", "LLMValueFunction"]

CLITICS = {"'s", "n't", "'re", "'ve", "'ll", "'d", "'m"}
NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "...", "%"}
NO_SPACE_AFTER = {"(", "$"}
DEFAULT_PROMPT = ("Is the sentiment of the following text positive or negative? "
                  "Answer with a single word.\n\nText: {text}")


@dataclass
class Text:
    """A tokenized text; ``players`` are the positions of the tokens that act as players."""

    tokens: list
    players: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.players)

    def render(self, keep: Sequence[bool]) -> str:
        keep_tok = [True] * len(self.tokens)
        for flag, i in zip(keep, self.players):
            keep_tok[i] = bool(flag)
        out, prev_kept = [], False
        for t, k in zip(self.tokens, keep_tok):
            if not k:
                prev_kept = False
                continue
            if out and ((t.lower() in CLITICS and prev_kept) or t in NO_SPACE_BEFORE or out[-1] in NO_SPACE_AFTER):
                out[-1] += t
            else:
                out.append(t)
            prev_kept = True
        return " ".join(out)


_TOKEN = re.compile(r"\w+(?:[-']\w+)*|\.\.\.|[^\w\s]", re.UNICODE)
_CLITIC = re.compile(r"^(.+?)(n't|'s|'re|'ve|'ll|'d|'m)$", re.IGNORECASE)


def split_words(text: str, players: Sequence[int] | None = None) -> Text:
    """Split ``text`` into words, clitics and punctuation; by default every word or clitic is a player."""
    tokens = []
    for t in _TOKEN.findall(text):
        m = _CLITIC.match(t)
        tokens += [m.group(1), m.group(2)] if m else [t]
    if players is None:
        players = [i for i, t in enumerate(tokens) if re.search(r"\w", t)]
    return Text(tokens, list(players))


def coalition_texts(text: Text) -> list[str]:
    """Texts of all ``2**n`` coalitions in the flat order of the value tensor (player 0 most significant)."""
    return [text.render(x) for x in itertools.product((0, 1), repeat=text.n)]


def answer_token_ids(tokenizer, words: Sequence[str]) -> list[int]:
    """First token ids of each word, capitalized or not, with and without a leading space."""
    ids = set()
    for w in words:
        for v in (w, w.capitalize(), " " + w, " " + w.capitalize()):
            e = tokenizer.encode(v, add_special_tokens=False)
            if e:
                ids.add(e[0])
    return sorted(ids)


class LLMValueFunction:
    """Value function ``S -> log-odds`` of a causal language model.

    Parameters
    ----------
    model, tokenizer
        A ``transformers`` causal LM and its tokenizer.
    prompt
        Instruction with a ``{text}`` field.
    positive, negative
        Answer words whose first tokens define the two answer sets.
    chat
        Wrap the prompt in the tokenizer's chat template.
    template_kwargs
        Extra arguments for ``apply_chat_template``, e.g. ``{"enable_thinking": False}`` for Qwen3.
    """

    def __init__(self, model, tokenizer, prompt: str = DEFAULT_PROMPT, positive=("positive",),
                 negative=("negative",), chat: bool = True, template_kwargs: dict | None = None,
                 batch_size: int = 32):
        self.model = model
        self.tok = tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.prompt = prompt
        self.chat = chat
        self.template_kwargs = template_kwargs or {}
        self.batch_size = batch_size
        self.pos = answer_token_ids(tokenizer, positive)
        self.neg = answer_token_ids(tokenizer, negative)
        if not self.pos or not self.neg or set(self.pos) & set(self.neg):
            raise ValueError(f"answer token sets must be nonempty and disjoint: {self.pos}, {self.neg}")

    def _prompts(self, texts):
        if not self.chat:
            return [self.prompt.format(text=t) for t in texts]
        return [self.tok.apply_chat_template([{"role": "user", "content": self.prompt.format(text=t)}],
                                             tokenize=False, add_generation_prompt=True, **self.template_kwargs)
                for t in texts]

    def evaluate(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        import torch

        bs = batch_size or self.batch_size
        prompts = self._prompts(texts)
        dev = next(self.model.parameters()).device
        out = np.empty(len(prompts))
        with torch.inference_mode():
            for a in range(0, len(prompts), bs):
                enc = self.tok(prompts[a:a + bs], return_tensors="pt", padding=True,
                               add_special_tokens=not self.chat).to(dev)
                pos_ids = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                try:
                    logits = self.model(**enc, position_ids=pos_ids, logits_to_keep=1).logits
                except TypeError:
                    logits = self.model(**enc, position_ids=pos_ids).logits
                logits = logits[:, -1, :].float()
                lp = torch.log_softmax(logits, dim=-1)
                v = torch.logsumexp(lp[:, self.pos], -1) - torch.logsumexp(lp[:, self.neg], -1)
                out[a:a + bs] = v.double().cpu().numpy()
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("non-finite values; try float32 or a smaller batch")
        return out

    def value_tensor(self, text: Text | str, noise_samples: int = 0, rng=None):
        """Exact value tensor of ``text``.

        With ``noise_samples > 0`` that many random coalitions are evaluated again with a different batch
        composition, and the relative noise energy ``mean(diff^2) / var(v)`` is returned as well.
        """
        if isinstance(text, str):
            text = split_words(text)
        if text.n > 20:
            raise ValueError(f"{text.n} players means {2 ** text.n} forward passes; select fewer players")
        texts = coalition_texts(text)
        v = self.evaluate(texts)
        V = v.reshape((2,) * text.n)
        if not noise_samples:
            return V
        rng = np.random.default_rng(rng)
        idx = rng.choice(len(texts), size=min(noise_samples, len(texts)), replace=False)
        v2 = self.evaluate([texts[i] for i in idx], batch_size=max(1, self.batch_size // 2 - 1))
        noise = float(np.mean((v2 - v[idx]) ** 2) / np.var(v)) if np.var(v) > 0 else 0.0
        return V, noise
