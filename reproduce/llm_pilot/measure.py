# -*- coding: utf-8 -*-
"""Exact value tensors of an instruction-tuned LLM on the pilot sentences.

For a sentence with N = 12 word players and a coalition S, the review text keeps the words in S (punctuation is
always kept) and the value is the log-odds of the answer "positive" against "negative" at the first answer token,
    v(S) = logsumexp(log p[positive variants]) - logsumexp(log p[negative variants]).
All 2^N coalitions are evaluated, so the value tensor is exact up to floating-point noise. The noise level is
measured by re-evaluating NOISE_K random coalitions per sentence in a different batch composition.

usage: python measure.py --model Qwen/Qwen3-8B --out values_qwen3_8b.npz [--device cuda] [--limit-sent 1]
       [--limit-coal 64] [--batch 128]
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
CLITICS = {"'s", "n't", "'re", "'ve", "'ll", "'d", "'m"}
NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", "''", ")", "..."}
PROMPT = ("Is the sentiment of the following movie review positive or negative? "
          "Answer with a single word.\n\nReview: {text}")
NOISE_K = 256


def detok(tokens, keep):
    """Join the kept tokens; a clitic attaches only to its own host, closing punctuation to the previous token."""
    out = []
    prev_kept = False
    for i, t in enumerate(tokens):
        if not keep[i]:
            prev_kept = False
            continue
        if out and ((t in CLITICS and prev_kept) or t in NO_SPACE_BEFORE):
            out[-1] = out[-1] + t
        elif out and out[-1] in ("``", "("):
            out[-1] = out[-1] + t
        else:
            out.append(t)
        prev_kept = True
    s = " ".join(out).replace("``", '"').replace("''", '"')
    return s


def coalition_texts(sent):
    toks, players = sent["tokens"], sent["players"]
    n = len(players)
    texts = []
    for x in itertools.product([0, 1], repeat=n):          # binary order, player 1 = most significant bit
        keep = [True] * len(toks)
        for b, i in zip(x, players):
            keep[i] = bool(b)
        texts.append(detok(toks, keep))
    return texts


def answer_ids(tok, words):
    ids = set()
    for w in words:
        for v in (w, w.capitalize(), " " + w, " " + w.capitalize()):
            e = tok.encode(v, add_special_tokens=False)
            if e:
                ids.add(e[0])
    return sorted(ids)


def build_prompts(tok, texts, model_name):
    msgs = [[{"role": "user", "content": PROMPT.format(text=t)}] for t in texts]
    kw = {"enable_thinking": False} if "qwen3" in model_name.lower() else {}
    return [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **kw) for m in msgs]


@torch.inference_mode()
def values(model, tok, prompts, pos, neg, batch, device):
    out = np.empty(len(prompts), dtype=np.float64)
    for a in range(0, len(prompts), batch):
        enc = tok(prompts[a:a + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        v = torch.logsumexp(lp[:, pos], dim=-1) - torch.logsumexp(lp[:, neg], dim=-1)
        out[a:a + batch] = v.double().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit-sent", type=int, default=0)
    ap.add_argument("--limit-coal", type=int, default=0)
    a = ap.parse_args()
    if a.device == "cuda":
        assert torch.cuda.is_available()
    sents = json.load(open(os.path.join(HERE, "sentences.json"), encoding="utf-8"))["sentences"]
    if a.limit_sent:
        sents = sents[:a.limit_sent]
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
    pos, neg = answer_ids(tok, ["positive"]), answer_ids(tok, ["negative"])
    assert pos and neg and not set(pos) & set(neg), (pos, neg)
    rng = np.random.default_rng(2026)
    res = {"model": a.model, "dtype": a.dtype, "batch": a.batch, "prompt": PROMPT, "pos_ids": pos, "neg_ids": neg,
           "sentences": []}
    V_all, noise_all = [], []
    t0 = time.time()
    for k, s in enumerate(sents):
        texts = coalition_texts(s)
        if a.limit_coal:
            texts = texts[:a.limit_coal]
        prompts = build_prompts(tok, texts, a.model)
        v = values(model, tok, prompts, pos, neg, a.batch, a.device)
        # noise: re-evaluate a random subset, shuffled and with a different batch size
        sub = rng.choice(len(prompts), size=min(NOISE_K, len(prompts)), replace=False)
        v2 = values(model, tok, [prompts[i] for i in sub], pos, neg, max(1, a.batch // 2 - 1), a.device)
        noise = v2 - v[sub]
        assert np.isfinite(v).all() and np.isfinite(v2).all(), "non-finite values (dtype overflow?)"
        V_all.append(v)
        noise_all.append(noise)
        res["sentences"].append({"idx": s["idx"], "split": s["split"], "group": s["group"],
                                 "full_text": texts[-1], "v_full": float(v[-1]), "v_empty": float(v[0]),
                                 "noise_rms": float(np.sqrt(np.mean(noise ** 2))), "std_v": float(np.std(v))})
        print(f"[{k + 1}/{len(sents)}] {s['group']} {s['split']}:{s['idx']} v(full)={v[-1]:+.3f} "
              f"std={np.std(v):.3f} noise_rms={np.sqrt(np.mean(noise ** 2)):.2e} ({time.time() - t0:.0f} s)",
              flush=True)
    np.savez_compressed(a.out, V=np.array(V_all), noise=np.array(noise_all, dtype=object), allow_pickle=True)
    with open(os.path.splitext(a.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print("done", a.out, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
