# -*- coding: utf-8 -*-
"""Deterministic choice of the pilot sentences from SST-2 (validation split first, then the unlabelled test split).

Players are the word tokens of a sentence (tokens that contain a letter, including clitics such as n't and 's).
Punctuation tokens are not players and are always kept. A sentence qualifies if it has exactly N_PLAYERS word
tokens. Sentences that contain a negator form group "neg", the others group "plain". The first PER_GROUP
qualifying sentences of each group in dataset order are taken.
"""
import glob
import json
import os
import re

import pandas as pd
from huggingface_hub import snapshot_download

N_PLAYERS = 12
PER_GROUP = 12
NEGATORS = {"not", "n't", "no", "never", "nothing", "nobody", "none", "neither", "nor", "without", "hardly"}
HERE = os.path.dirname(os.path.abspath(__file__))


def is_word(tok):
    return re.search(r"[a-z]", tok) is not None and not (tok.startswith("-") and tok.endswith("-"))


def main():
    root = snapshot_download("stanfordnlp/sst2", repo_type="dataset",
                             allow_patterns=["data/validation-*.parquet", "data/test-*.parquet", "README.md"])
    parts = []
    for split in ("validation", "test"):
        d = pd.read_parquet(sorted(glob.glob(os.path.join(root, "data", f"{split}-*.parquet")))[0])
        d["split"] = split
        parts.append(d.sort_values("idx"))
    df = pd.concat(parts, ignore_index=True)
    groups = {"neg": [], "plain": []}
    for row in df.itertuples():
        toks = row.sentence.strip().split()
        if any(t.startswith("-") and t.endswith("-") for t in toks):      # -lrb- / -rrb- brackets
            continue
        words = [t for t in toks if is_word(t)]
        if len(words) != N_PLAYERS:
            continue
        g = "neg" if any(w in NEGATORS for w in words) else "plain"
        if len(groups[g]) < PER_GROUP:
            groups[g].append({"split": row.split, "idx": int(row.idx), "label": int(row.label), "tokens": toks,
                              "players": [i for i, t in enumerate(toks) if is_word(t)],
                              "negator_players": [k for k, i in enumerate(i for i, t in enumerate(toks) if is_word(t))
                                                  if toks[i] in NEGATORS]})
    for g in groups:
        assert len(groups[g]) == PER_GROUP, (g, len(groups[g]))
    out = {"source": "stanfordnlp/sst2 validation then test (test labels are -1)", "n_players": N_PLAYERS, "negators": sorted(NEGATORS),
           "sentences": [dict(group=g, **s) for g in ("neg", "plain") for s in groups[g]]}
    with open(os.path.join(HERE, "sentences.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    for s in out["sentences"]:
        print(s["group"], s["split"], s["idx"], s["label"], s["negator_players"], " ".join(s["tokens"]))


if __name__ == "__main__":
    main()
