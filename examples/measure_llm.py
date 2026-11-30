"""Measure the exact value tensor of a Hugging Face causal LM on one sentence and profile it.

    python examples/measure_llm.py Qwen/Qwen3-1.7B "the plot is thin but the acting never lets you down"

Needs a GPU for models above ~1B parameters (2**n forward passes for n word players).
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import cutrank as cr
from cutrank.llm import LLMValueFunction, split_words

model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-1.7B"
sentence = sys.argv[2] if len(sys.argv) > 2 else "the plot is thin but the acting never lets you down"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
vf = LLMValueFunction(model, tok, batch_size=32,
                      template_kwargs={"enable_thinking": False} if "qwen3" in model_id.lower() else None)

text = split_words(sentence)
V, noise = vf.value_tensor(text, noise_samples=128, rng=0)
words = [text.tokens[i] for i in text.players]
print("players:", words)
print(f"v(full sentence) = {V.reshape(-1)[-1]:+.3f}, relative noise energy {noise:.1e}\n")
print(cr.format_profile(cr.cut_profile(V)))

spec = cr.interaction_spectrum(V)
print("\nvariance by interaction order:", np.round(spec[1:6], 3))
res = cr.optimize_order(V)
print("TT bond dimensions, word order :", res.natural_ranks)
print("TT bond dimensions, found order:", res.ranks, "->", [words[i] for i in res.order])
np.save("value_tensor.npy", V)
