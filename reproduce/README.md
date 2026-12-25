# Reproducing the paper

This folder holds the code and data of the numerical verification (Section 9) and of the language-model pilot
(Section 10) of the paper.

## Numerical verification

```bash
python verify.py             # full run: 6,720 random games and the structured families, about 20 s
python verify.py --quick     # smaller run (672 games)
python verify.py --strict    # every comparison slack set to zero
```

Needs only numpy and scipy. The script checks Theorems 1 to 5, Propositions 1 to 7 and the applicable items of
Corollary 1.1 on random and structured games, computes integer ranks exactly over GF(p) with p = 10^9 + 7, prints
every count, error and extreme value, and exits with code 0 only if no violation is found.

## Language-model pilot

[`llm_pilot/`](llm_pilot/) holds the sentence selection, the measurement and analysis scripts, and the measured
value tensors of the six models (`values_*.npz`, 24 sentences x 4,096 coalitions each); see
[`llm_pilot/README.md`](llm_pilot/README.md). The analysis runs on the stored tensors without a GPU and reproduces
`results.json` exactly:

```bash
cd llm_pilot
python analyze.py values_qwen3_1p7b.npz values_qwen3_4b.npz values_qwen3_8b.npz \
                  values_olmo2_1b.npz values_olmo2_7b.npz values_mistral_7b.npz --out results.json
```

The same tensors are bundled for the library in `examples/data/sst2_value_tensors.npz`.

## Study of 1,960 value tables

[`llm_study/`](llm_study/) measures cut ranks, player orderings, the truncation certificate and Shapley values after
truncation on the exact value tables of nine language models; see [`llm_study/README.md`](llm_study/README.md).

## Layout

| Path | Content |
|:--|:--|
| `verify.py` | numerical verification of every theorem and proposition |
| `llm_pilot/select_sentences.py` | deterministic choice of the 24 SST-2 sentences |
| `llm_pilot/measure.py` | exact value tensors of one model (GPU) |
| `llm_pilot/analyze.py` | eps-ranks, cross-cut shares, Renyi entropies, interaction orders, word order against random orders, negation comparison |
| `llm_pilot/values_*.npz`, `values_*.json` | measured tensors and per-sentence metadata |
| `llm_pilot/results.json`, `analyze_output.txt` | stored results of the analysis |
| `llm_study/` | protocol, scripts and stored outputs of the study of 1,960 value tables |
