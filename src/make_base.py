"""Create the shared starting checkpoint models/base/ that every model fine-tunes from.

  - microsoft/codebert-base as a RobertaForSequenceClassification with 3 outputs (A, B, Other)
  - the 8 marker tokens of the model input (<bug> </bug> <ctx> </ctx> [TEST] <sep> <fix> </fix>),
    added as single special tokens; the embedding matrix is resized exactly once, here
  - ONE 3-class head (dense + out_proj), created here once with seed 42. Every model keeps
    this head frozen, so the merged encoder can use exactly the same head.

Same token setup as merge-defect-pred/src/make_base_checkpoint.py (variant "edit").

--k3 makes models/base_k3/ from models/base/ for the k = 3 runs: the same encoder and the same head
`dense` layer; `out_proj` gets 4 rows [A, B, C, Other], where A, B and Other are copied from the
3-class head and only the C row is new (seeded init). A specialist uses only `dense` and its own row,
so the k = 2 Specialists A and B fit this head unchanged (reports/k3_settings_rationale.md).

Usage:  .venv/bin/python src/make_base.py [--k3]
"""
import argparse
import json

import pandas as pd
import torch
from transformers import AddedToken, AutoModelForSequenceClassification, AutoTokenizer

from common import (BASE_K2, BASE_K3, CLASSES, CODEBERT_CACHE, DATA, K, MAX_LEN, SEED, TEXT, head_state,
                    load_model)

BASE = BASE_K2

BASE_MODEL = "microsoft/codebert-base"
TOKENS = ["<bug>", "</bug>", "<ctx>", "</ctx>", "[TEST]", "<sep>", "<fix>", "</fix>"]


def make_k3() -> None:
    """models/base_k3: models/base with the head's out_proj extended from [A, B, Other] to [A, B, C, Other]."""
    assert K == 3, "run with K=3 (the 4-class CLASSES and label names)"
    torch.manual_seed(SEED)
    old = AutoModelForSequenceClassification.from_pretrained(BASE_K2)
    new = AutoModelForSequenceClassification.from_pretrained(
        BASE_K2, num_labels=len(CLASSES), ignore_mismatched_sizes=True,   # out_proj: fresh, seeded init
        id2label=dict(enumerate(CLASSES)), label2id={c: i for i, c in enumerate(CLASSES)})
    with torch.no_grad():
        for new_row, old_row in [(0, 0), (1, 1), (3, 2)]:                  # A, B, Other keep their rows
            new.classifier.out_proj.weight[new_row] = old.classifier.out_proj.weight[old_row]
            new.classifier.out_proj.bias[new_row] = old.classifier.out_proj.bias[old_row]
    o, n = old.state_dict(), new.state_dict()
    assert all(torch.equal(o[k], n[k]) for k in o if not k.startswith("classifier.out_proj")), "encoder or dense changed"
    assert torch.equal(n["classifier.out_proj.weight"][[0, 1, 3]], o["classifier.out_proj.weight"])
    assert torch.equal(n["classifier.out_proj.bias"][[0, 1, 3]], o["classifier.out_proj.bias"])
    BASE_K3.mkdir(parents=True, exist_ok=True)
    new.save_pretrained(BASE_K3)
    AutoTokenizer.from_pretrained(BASE_K2).save_pretrained(BASE_K3)
    reloaded = load_model(BASE_K3)
    assert all(torch.equal(v, head_state(reloaded)[k]) for k, v in head_state(new).items()), "head not saved"
    info = json.loads((BASE_K2 / "base_info.json").read_text()) | {
        "head": "4 classes " + str(CLASSES), "made_from": "models/base",
        "out_proj_rows": "A, B, Other copied from models/base; C new (seed 42)",
        "c_row_norm": float(n["classifier.out_proj.weight"][2].norm())}
    (BASE_K3 / "base_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k3", action="store_true", help="make models/base_k3 from models/base")
    if ap.parse_args().k3:
        return make_k3()
    assert K == 2, "models/base is the 3-class (K=2) checkpoint"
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
