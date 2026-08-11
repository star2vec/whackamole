"""Boundary-mapping and alignment tests for cache.py (tokenizer only — no
model weights, so these stay fast)."""

import copy

import pytest

from whackamole.cache import IM_END, MODEL_ID, render_and_map, tokenize_corpus
from whackamole.gen import generate


@pytest.fixture(scope="session")
def tokenizer():
    transformers = pytest.importorskip("transformers")
    return transformers.AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture(scope="session")
def small_corpus():
    return generate(n=30, seed=7)


def test_boundaries_valid(tokenizer, small_corpus):
    im_end_id = tokenizer.convert_tokens_to_ids(IM_END)
    for traj in small_corpus:
        ids, bounds = render_and_map(traj, tokenizer)
        assert len(bounds) == len(traj["positions"])
        assert bounds == sorted(set(bounds)), "boundaries must strictly increase"
        assert all(0 <= b < len(ids) for b in bounds)
        assert all(ids[b] == im_end_id for b in bounds), (
            f"{traj['traj_id']}: boundary token is not {IM_END}"
        )


def test_metadata_rows_align_with_corpus(tokenizer, small_corpus):
    items = tokenize_corpus(small_corpus, tokenizer)
    assert [it["traj_id"] for it in items] == [t["traj_id"] for t in small_corpus]
    for traj, item in zip(small_corpus, items):
        assert [r["label"] for r in item["rows"]] == [
            p["label"] for p in traj["positions"]
        ]
        assert [r["kind"] for r in item["rows"]] == [
            p["kind"] for p in traj["positions"]
        ]
        assert all(r["traj_token_len"] == len(item["ids"]) for r in item["rows"])


def test_leakage_guard_fires(tokenizer, small_corpus):
    doctored = copy.deepcopy(small_corpus[0])
    doctored["messages"][-1]["content"] += " session authed"
    with pytest.raises(ValueError, match="leakage"):
        render_and_map(doctored, tokenizer)
