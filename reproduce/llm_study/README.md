# Exact value tables of language models

Cut ranks, player orderings, truncation certificate and Shapley values for the 1,960 value tables of
[ExactLLM](https://github.com/oguzhankatar/ExactLLM). Runs on a CPU; needs numpy and scipy.

| File | Content |
|:--|:--|
| `PROTOCOL.md` | questions, definitions and what was added after the full run |
| `cutstudy.py` | spectra of all cuts, orderings, sizes at equal error, certificate, permutation null |
| `cutextra.py` | sign null, standard bound, Shapley values after truncation |
| `report.py` | medians, bootstrap intervals, table rows and figure data |
| `study_macros.tex`, `figdata/` | output of `report.py` |
| `run/`, `runx/` | outputs per model (4 parts for N = 12, 8 parts for N = 16) |

```bash
python cutstudy.py --selftest
python cutstudy.py ExactLLM/values/qwen3_1p7b_n12.npz run/qwen3_1p7b_n12_0.npz 0/4
python cutextra.py ExactLLM/values/qwen3_1p7b_n12.npz runx/qwen3_1p7b_n12_0.npz 0/4
python report.py run ExactLLM/results runx
```
