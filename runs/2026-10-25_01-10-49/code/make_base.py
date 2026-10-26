"""Create the shared starting checkpoint models/base/ that every model fine-tunes from.

  - microsoft/codebert-base as a RobertaForSequenceClassification with 3 outputs (A, B, Other)
  - the 8 marker tokens of the model input (<bug> </bug> <ctx> </ctx> [TEST] <sep> <fix> </fix>),
    added as single special tokens; the embedding matrix is resized exactly once, here
  - ONE 3-class head (dense + out_proj), created here once with seed 42. Every model keeps
    this head frozen, so the merged encoder can use exactly the same head.

Same token setup as merge-defect-pred/src/make_base_checkpoint.py (variant "edit").

Usage:  .venv/bin/python src/make_base.py
"""
import json

import pandas as pd
import torch
from transformers import AddedToken, AutoModelForSequenceClassification, AutoTokenizer

from common import BASE, CLASSES, CODEBERT_CACHE, DATA, MAX_LEN, SEED, TEXT, head_state, load_model

BASE_MODEL = "microsoft/codebert-base"
TOKENS = ["<bug>", "</bug>", "<ctx>", "</ctx>", "[TEST]", "<sep>", "<fix>", "</fix>"]


def main() -> None:
    torch.manual_seed(SEED)
    cache = str(CODEBERT_CACHE) if CODEBERT_CACHE.exists() else None
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, cache_dir=cache)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(CLASSES), cache_dir=cache,
        id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)})
    old_vocab = len(tok)
    # lstrip=True absorbs the space in front of a marker, so it doesn't become its own token.
    tok.add_special_tokens({"additional_special_tokens":
                            [AddedToken(t, lstrip=True, special=True) for t in TOKENS]})
    model.resize_token_embeddings(len(tok))
    ids = tok.convert_tokens_to_ids(TOKENS)

    df = pd.read_parquet(DATA)
    for col in TEXT.values():  # every marker in the data must map to exactly one token id
        text = df[col].iloc[0]
        enc = tok(text).input_ids
        for t, i in zip(TOKENS, ids):
            assert text.count(t) == enc.count(i), f"{t} is not a single token"

    BASE.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(BASE)
    tok.save_pretrained(BASE)
    reloaded = load_model(BASE)
    assert all(torch.equal(v, head_state(reloaded)[k]) for k, v in head_state(model).items()), "head not saved"

    lengths = {col: df[col].map(lambda t: len(tok(t).input_ids)) for col in TEXT.values()}
    info = {"base_model": BASE_MODEL, "old_vocab": old_vocab, "new_vocab": len(tok),
            "added_tokens": dict(zip(TOKENS, ids)), "head": "3 classes " + str(CLASSES), "seed": SEED,
            "tokens": {col: {"median": int(l.median()), "p99": int(l.quantile(0.99)),
                             f"share_over_{MAX_LEN}": round(float((l > MAX_LEN).mean()), 4)}
                       for col, l in lengths.items()}}
    (BASE / "base_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
