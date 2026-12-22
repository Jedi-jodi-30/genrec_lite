"""Checks on a small synthetic dataset, and on the real builds when present."""
import json

import numpy as np
import polars as pl
import pytest

from genrec.config import ROOT
from genrec.data.build import build, user_segment
from genrec.eval.harness import evaluate, load_eval
from genrec.rankers.baselines import PopularityRanker, RandomRanker


class Oracle:
    name = "oracle"

    def score(self, data):
        return (data.candidates == data.requests["target"].to_numpy()[:, None]).astype(float)


def make_cfg(path, simulate=False):
    return dict(name="toy", out_dir=path, seed=1, val_quantile=0.8, test_quantile=0.9, n_candidates=20,
                max_history=50, max_requests_per_segment=40, simulate_short_histories=simulate)


def toy():
    rng = np.random.default_rng(0)
    n = 12000
    items = pl.DataFrame({"item_id": [f"i{i}" for i in range(400)], "title": [f"T{i}" for i in range(400)],
                          "genres": [["g"]] * 400, "year": [2000] * 400, "text": ["t"] * 400})
    ts = np.sort(rng.integers(0, 100_000, n))
    # Items launch over time, so late windows contain new items.
    item = (rng.random(n) * (100 + 300 * ts / 100_000)).astype(int)
    user = (600 * rng.random(n) ** 2).astype(int)
    return pl.DataFrame({"user_id": [f"u{u}" for u in user], "item_id": [f"i{i}" for i in item],
                         "rating": np.ones(n, np.float32), "ts": ts}), items


@pytest.fixture(scope="module")
def toy_dir(tmp_path_factory):
    p = tmp_path_factory.mktemp("toy")
    build(make_cfg(p), *toy())
    return p


REAL = [ROOT / "data/processed" / d for d in ("ml-1m", "amazon-video-games")]


@pytest.fixture(params=["toy", *REAL], ids=["toy", "ml-1m", "amazon"])
def built(request, toy_dir):
    p = toy_dir if request.param == "toy" else request.param
    if not (p / "manifest.json").exists():
        pytest.skip("dataset not built")
    return p


@pytest.mark.parametrize("split", ["val", "test"])
def test_no_leakage_and_valid_candidates(built, split):
    man = json.loads((built / "manifest.json").read_text())
    inter = pl.read_parquet(built / "interactions.parquet")
    req = pl.read_parquet(built / f"requests_{split}.parquet")
    items = pl.read_parquet(built / "items.parquet").select("item", "first_seen")
    t1, t2 = man["val_cutoff"], man["test_cutoff"]
    assert inter.filter(pl.col("split") == "train")["ts"].max() < t1
    lo, hi = (t1, t2) if split == "val" else (t2, float("inf"))
    assert req["request_ts"].min() >= lo and req["request_ts"].max() < hi

    # Every history item was consumed strictly before the request.
    h = req.select("request", "user", "request_ts", pl.col("history").alias("item")).explode("item").drop_nulls("item")
    j = h.join(inter.select("user", "item", "ts"), on=["user", "item"], how="left")
    assert j["ts"].null_count() == 0 and (j["ts"] < j["request_ts"]).all()

    # Candidates: fixed size, no repeats, exactly one owned item (the target), all already launched.
    c = req.select("request", "user", "target", "request_ts", pl.col("candidates").alias("item")).explode("item")
    size = req["candidates"].list.len().unique().to_list()
    assert len(size) == 1 and c.select("request", "item").is_duplicated().sum() == 0
    own = c.join(inter.select("user", "item"), on=["user", "item"], how="semi")
    assert own.height == req.height and (own["item"] == own["target"]).all()
    launched = c.join(items, on="item")
    assert (launched["first_seen"] <= launched["request_ts"]).all()

    new = req.join(items, left_on="target", right_on="item")
    assert (new["new_item"] == (new["first_seen"] >= lo)).all()


@pytest.mark.parametrize("split", ["val", "test"])
def test_target_position_is_uninformative(built, split):
    req = pl.read_parquet(built / f"requests_{split}.parquet").filter(~pl.col("simulated"))
    c = np.array(req["candidates"].to_list())
    pos = (c == req["target"].to_numpy()[:, None]).argmax(1) / (c.shape[1] - 1)
    assert abs(pos.mean() - 0.5) < 4 * 0.3 / np.sqrt(len(pos))


def test_segment_boundaries():
    assert [user_segment(n) for n in (0, 1, 4, 5, 20, 21)] == ["no_history", "cold", "cold", "sparse", "sparse", "heavy"]


def test_build_is_deterministic(tmp_path, toy_dir):
    assert build(make_cfg(tmp_path), *toy()) == json.loads((toy_dir / "manifest.json").read_text())


def test_weights_restore_population(toy_dir):
    man = json.loads((toy_dir / "manifest.json").read_text())["requests"]["test"]
    req = pl.read_parquet(toy_dir / "requests_test.parquet")
    got = dict(req.group_by("segment").agg(pl.col("weight").sum()).iter_rows())
    assert got == pytest.approx(man["users_before_sampling"])


def test_simulated_requests_pair_with_heavy_and_are_not_pooled(tmp_path):
    cfg = make_cfg(tmp_path, simulate=True)
    build(cfg, *toy())
    data = load_eval(cfg, "test")
    parts = {s: data.requests.filter(pl.col("segment") == s) for s in ("heavy", "cold_sim", "sparse_sim")}
    for s, (lo, hi) in {"cold_sim": (1, 4), "sparse_sim": (5, 20)}.items():
        assert parts[s].select("user", "target", "candidates").equals(parts["heavy"].select("user", "target", "candidates"))
        assert parts[s]["history"].list.len().is_between(lo, hi).all()
        assert (parts[s]["history"].list.len() == parts[s]["hist_len"]).all()
    res = evaluate([RandomRanker()], data, n_boot=50)
    assert res.filter(pl.col("segment") == "overall")["requests"][0] == parts["heavy"].height


def test_harness_bounds_and_tamper_check(tmp_path):
    cfg = make_cfg(tmp_path)
    build(cfg, *toy())
    data = load_eval(cfg, "test")
    assert data.past["ts"].max() < json.loads((tmp_path / "manifest.json").read_text())["test_cutoff"]
    res = evaluate([Oracle(), RandomRanker(), PopularityRanker()], data, baseline="random", n_boot=100)
    assert (res.filter(pl.col("ranker") == "oracle")["ndcg@10"] == 1).all()
    assert (res.filter(pl.col("ranker") == "random")["gain"] == 0).all()
    data.requests.with_columns(pl.lit(0).alias("target")).write_parquet(tmp_path / "requests_test.parquet")
    with pytest.raises(RuntimeError):
        load_eval(cfg, "test")
