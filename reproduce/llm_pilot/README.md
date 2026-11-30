# Language-model pilot

Exact value tensors of six instruction-tuned LLMs (Qwen3 1.7B/4B/8B, OLMo-2 1B/7B Instruct,
Mistral-7B-Instruct-v0.3) on 24 SST-2 sentences with N = 12 word players.

| File | Role |
|:--|:--|
| `select_sentences.py` | Deterministic sentence choice from `stanfordnlp/sst2` (validation, then test); writes `sentences.json` |
| `measure.py` | Evaluates all 2^12 coalitions per sentence; v(S) = log-odds of "positive" against "negative" at the first answer token (capitalized and uncapitalized, with and without a leading space; Qwen3 thinking mode disabled); writes `values_*.npz` and `values_*.json` (per-sentence noise estimate included) |
| `analyze.py` | eps-ranks, cross-cut shares, Renyi entropies, checks of Theorems 3, 4 and 5, Fourier energy by interaction order, word order against 50 random orders, negation/plain comparison (Mann-Whitney); `--selftest` checks known games; writes `results.json` |
| `values_*.npz`, `values_*.json` | The measured value tensors (24 x 4096 per model) and their metadata |
| `results.json`, `analyze_output.txt` | Results and console output of the analysis |

## Reproduce

```
python select_sentences.py
python measure.py --model Qwen/Qwen3-1.7B --out values_qwen3_1p7b.npz --device cuda --dtype float16 --batch 32
python measure.py --model Qwen/Qwen3-4B --out values_qwen3_4b.npz --device cuda --dtype float16 --batch 32
python measure.py --model Qwen/Qwen3-8B --out values_qwen3_8b.npz --device cuda --dtype float16 --batch 32
python measure.py --model allenai/OLMo-2-0425-1B-Instruct --out values_olmo2_1b.npz --device cuda --dtype float16 --batch 32
python measure.py --model allenai/OLMo-2-1124-7B-Instruct --out values_olmo2_7b.npz --device cuda --dtype float16 --batch 32
python measure.py --model mistralai/Mistral-7B-Instruct-v0.3 --out values_mistral_7b.npz --device cuda --dtype float16 --batch 32
python analyze.py values_qwen3_1p7b.npz values_qwen3_4b.npz values_qwen3_8b.npz values_olmo2_1b.npz values_olmo2_7b.npz values_mistral_7b.npz --out results.json
```

The analysis needs only numpy and scipy and runs on the stored tensors; the measurement needs a GPU, torch and
transformers. Run on one RTX 4090 (24 GB) with transformers 5.20 and PyTorch 2.11; about two to ten minutes per
model. Only safetensors weights are loaded; no remote code is executed. bfloat16 gave about ten times larger
batch-composition noise than float16, so float16 is used. Words are removed by deletion; punctuation is always
kept; clitics (n't, 's) attach only to their own host word.

Result of the reported run: 1,584 cuts, 0 violations of Theorems 3, 4 and 5; largest relative noise 1.8e-4.

The 24 sentences in `sentences.json` are quoted from the Stanford Sentiment Treebank (Socher et al., 2013) as
distributed in `stanfordnlp/sst2`.
