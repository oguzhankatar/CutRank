"""Command line interface.

    cutrank analyze tensors.npz [--key V] [--index 0] [--eps 0.01] [--order]
    cutrank llm MODEL "text to explain" [--out tensor.npy] [--device cuda] [--dtype float16]
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from .entropy import interaction_spectrum
from .report import cut_profile, format_profile
from .tt import optimize_order, rank_profile, tt_parameters


def _load(path, key, index):
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=False) as z:
            A = z[key or z.files[0]]
    else:
        A = np.load(path, allow_pickle=False)
    if all(s == 2 for s in A.shape):
        return A
    lead = A.ndim - 1
    if len(index) > lead:
        raise SystemExit(f"array of shape {A.shape} takes at most {lead} indices")
    return A[tuple(index) + (0,) * (lead - len(index))]


def _summary(V, eps, search):
    n = int(np.log2(np.size(V)))
    V = np.asarray(V, float).reshape((2,) * n)
    print(f"players: {n}   coalitions: {2 ** n}")
    print(format_profile(cut_profile(V, eps=eps), eps))
    spec = interaction_spectrum(V)
    print("\nvariance share by interaction order |T|:")
    print("  " + "  ".join(f"{k}:{s:.3f}" for k, s in enumerate(spec) if k > 0))
    ranks = rank_profile(V, eps=eps, centered=True)
    print(f"\nTT bond dimensions (eps-ranks): {ranks}   parameters: {tt_parameters(ranks)}")
    if search:
        res = optimize_order(V, eps=eps)
        print(f"searched order: {list(res.order)}")
        print(f"bond dimensions: {res.ranks}   parameters: {res.params}   ({res.gain:.2f}x smaller)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cutrank", description="Cut-rank diagnostics of coalitional value tensors")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="profile a stored value tensor (.npy or .npz)")
    a.add_argument("path")
    a.add_argument("--key", help="array name inside an .npz file")
    a.add_argument("--index", type=int, nargs="*", default=[],
                   help="indices that select one tensor from a stacked array, e.g. --index 2 5")
    a.add_argument("--eps", type=float, default=1e-2)
    a.add_argument("--order", action="store_true", help="also search for a better player order")

    m = sub.add_parser("llm", help="measure the value tensor of a language model on one text")
    m.add_argument("model")
    m.add_argument("text")
    m.add_argument("--positive", nargs="+", default=["positive"])
    m.add_argument("--negative", nargs="+", default=["negative"])
    m.add_argument("--prompt", help="instruction with a {text} field")
    m.add_argument("--device", default="cuda")
    m.add_argument("--dtype", default="float16")
    m.add_argument("--batch", type=int, default=32)
    m.add_argument("--no-thinking", action="store_true", help="pass enable_thinking=False (Qwen3)")
    m.add_argument("--out", help="save the tensor as .npy")
    m.add_argument("--eps", type=float, default=1e-2)

    args = ap.parse_args(argv)
    if args.cmd == "analyze":
        V = _load(args.path, args.key, args.index)
        _summary(V, args.eps, args.order)
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .llm import DEFAULT_PROMPT, LLMValueFunction, split_words

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    model = model.to(args.device).eval()
    vf = LLMValueFunction(model, tok, prompt=args.prompt or DEFAULT_PROMPT, positive=args.positive,
                          negative=args.negative, batch_size=args.batch,
                          template_kwargs={"enable_thinking": False} if args.no_thinking else None)
    text = split_words(args.text)
    print("players:", [text.tokens[i] for i in text.players])
    V, noise = vf.value_tensor(text, noise_samples=128, rng=0)
    print(f"v(all words) = {V.reshape(-1)[-1]:+.3f}   relative noise energy = {noise:.1e}")
    if args.out:
        np.save(args.out, V)
    _summary(V, args.eps, search=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
