import numpy as np


def _expected(gain: np.ndarray, better: np.ndarray, ties: np.ndarray) -> np.ndarray:
    """Mean gain over the ranks a tied target could take, so ties earn no luck."""
    cum = np.concatenate([[0.0], np.cumsum(gain)])
    return (cum[better + ties + 1] - cum[better]) / (ties + 1)


def ranking_metrics(scores: np.ndarray, candidates: np.ndarray, target: np.ndarray, k: int = 10) -> dict:
    """Per-request NDCG@k, Recall@k and MRR with one relevant item.
    A target missing from the candidates (a retrieval miss) scores zero."""
    if scores.shape != candidates.shape:
        raise ValueError(f"scores {scores.shape} do not match candidates {candidates.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinity")
    is_target = candidates == target[:, None]
    if (is_target.sum(1) > 1).any():
        raise ValueError("target appears more than once in a candidate list")
    found = is_target.any(1)
    t = np.where(found, scores[np.arange(len(scores)), is_target.argmax(1)], 0)[:, None]
    better = (scores > t).sum(1)
    ties = np.maximum((scores == t).sum(1) - 1, 0)
    better, ties = np.where(found, better, 0), np.where(found, ties, 0)
    rank = np.arange(1, scores.shape[1] + 1)
    gains = {f"ndcg@{k}": np.where(rank <= k, 1 / np.log2(rank + 1), 0.0),
             f"recall@{k}": (rank <= k).astype(float), "mrr": 1 / rank}
    return {m: np.where(found, _expected(g, better, ties), 0.0) for m, g in gains.items()}


def top_k(scores: np.ndarray, candidates: np.ndarray, k: int = 10) -> np.ndarray:
    return np.take_along_axis(candidates, np.argsort(-scores, axis=1, kind="stable")[:, :k], axis=1)


def bootstrap_ci(x: np.ndarray, w: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95):
    """Weighted mean with a percentile interval. One request per user, so this
    resamples users. Pass per-user differences to compare two models (paired)."""
    rng, n = np.random.default_rng(seed), len(x)
    stats = np.empty(n_boot)
    for s in range(0, n_boot, 100):
        idx = rng.integers(0, n, (min(100, n_boot - s), n))
        stats[s:s + len(idx)] = (x[idx] * w[idx]).sum(1) / w[idx].sum(1)
    lo, hi = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
    return float(np.average(x, weights=w)), float(lo), float(hi)
