import math

import pytest

from rag.evals.metrics import (
    dedupe,
    hit_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from rag.models import GoldenItem

RANKED = ["a", "b", "c", "d", "e", "f"]


def test_dedupe_keeps_first_position():
    assert dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_recall_hit_and_mrr():
    assert recall_at_k(RANKED, {"b", "z"}, 5) == 0.5
    assert recall_at_k(RANKED, {"f"}, 5) == 0.0
    assert hit_at_k(RANKED, {"a"}, 1) == 1.0
    assert hit_at_k(RANKED, {"b"}, 1) == 0.0
    assert reciprocal_rank(RANKED, {"c"}, 10) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z"}, 10) == 0.0


def test_ndcg():
    assert ndcg_at_k(RANKED, {"a"}, 5) == 1.0
    # one relevant doc at rank 2: (1/log2(3)) / 1
    assert ndcg_at_k(RANKED, {"b"}, 5) == pytest.approx(1 / math.log2(3))
    # two relevant at ranks 1 and 3, ideal is ranks 1 and 2
    expected = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, {"a", "c"}, 5) == pytest.approx(expected)
    assert ndcg_at_k(RANKED, set(), 5) == 0.0


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([], 95) == 0.0


def test_golden_item_validation():
    with pytest.raises(ValueError):
        GoldenItem(id="x", question="q", type="single_hop", version="1.36")
    with pytest.raises(ValueError):
        GoldenItem(
            id="x", question="q", type="unanswerable", version="1.36", relevant_doc_ids=["a"]
        )
