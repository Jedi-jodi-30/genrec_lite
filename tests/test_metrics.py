import numpy as np
import pytest

from genrec.eval.metrics import bootstrap_ci, ranking_metrics, top_k

C = np.arange(100)[None, :]


def one(scores, target=0, cand=C):
    return {k: v[0] for k, v in ranking_metrics(np.asarray(scores, float)[None, :], cand, np.array([target])).items()}


def test_known_ranks():
    s = -np.arange(100)
    assert one(s, 0) == {"ndcg@10": 1, "recall@10": 1, "mrr": 1}
    assert one(s, 2)["ndcg@10"] == pytest.approx(0.5)          # rank 3: 1/log2(4)
    assert one(s, 9)["recall@10"] == 1
    assert one(s, 10)["recall@10"] == 0 and one(s, 10)["ndcg@10"] == 0
    assert one(s, 10)["mrr"] == pytest.approx(1 / 11)


def test_constant_scores_equal_random_expectation():
    m = one(np.zeros(100), 37)
    assert m["recall@10"] == pytest.approx(0.10)
    assert m["ndcg@10"] == pytest.approx(sum(1 / np.log2(r + 1) for r in range(1, 11)) / 100)


def test_retrieval_miss_scores_zero():
    assert set(one(np.arange(100), target=999).values()) == {0}


def test_bad_scores_rejected():
    with pytest.raises(ValueError):
        one(np.full(100, np.nan))
    with pytest.raises(ValueError):
        ranking_metrics(np.zeros((1, 5)), C, np.array([0]))


def test_top_k():
    assert top_k(np.array([[1.0, 3, 2]]), np.array([[7, 8, 9]]), 2).tolist() == [[8, 9]]


def test_bootstrap_covers_truth_and_uses_weights():
    rng = np.random.default_rng(1)
    hits = 0
    for i in range(200):
        _, lo, hi = bootstrap_ci(rng.normal(0.3, 1, 200), np.ones(200), 400, seed=i)
        hits += lo <= 0.3 <= hi
    assert 0.88 <= hits / 200 <= 0.99
    assert bootstrap_ci(np.array([0.0, 1.0]), np.array([1.0, 3.0]))[0] == 0.75
