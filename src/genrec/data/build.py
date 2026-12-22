"""Time split, evaluation requests, segments and frozen candidate lists.

Rules that prevent leakage:
- train / val / test are separated by two global time cutoffs.
- A request's history holds only interactions strictly before its target.
- Negatives are items already on sale (first seen) at request time that the
  user never interacts with, before or after.
- Popularity uses only interactions before the evaluated window opens.
"""
import hashlib
import json

import numpy as np
import polars as pl

SPLITS = ("val", "test")


def user_segment(n: int) -> str:
    if n == 0:
        return "no_history"
    return "cold" if n < 5 else "sparse" if n <= 20 else "heavy"


def index_tables(inter: pl.DataFrame, items: pl.DataFrame):
    """Keep each user's first interaction per item, drop items without text, add int ids."""
    inter = inter.sort("ts", "user_id", "item_id").unique(["user_id", "item_id"], keep="first", maintain_order=True)
    before = inter.height
    inter = inter.join(items.filter(pl.col("title") != "").select("item_id"), on="item_id", how="semi", maintain_order="left")
    dropped = before - inter.height
    users = inter.select("user_id").unique().sort("user_id").with_row_index("user")
    first = inter.group_by("item_id").agg(pl.col("ts").min().alias("first_seen"))
    items = items.join(first, on="item_id").sort("item_id").with_row_index("item")
    inter = (inter.join(users, on="user_id").join(items.select("item_id", "item"), on="item_id")
             .select(pl.col("user").cast(pl.Int64), pl.col("item").cast(pl.Int64), "rating", "ts")
             .sort("ts", "user", "item"))
    return inter, items.with_columns(pl.col("item").cast(pl.Int64)), dropped


def add_split(inter, val_q, test_q):
    t1, t2 = (int(inter["ts"].quantile(q, interpolation="nearest")) for q in (val_q, test_q))
    if not inter["ts"].min() < t1 < t2:
        raise ValueError("time cutoffs do not separate the data")
    split = pl.when(pl.col("ts") < t1).then(pl.lit("train")).when(pl.col("ts") < t2).then(pl.lit("val")).otherwise(pl.lit("test"))
    return inter.with_columns(split.alias("split")), t1, t2


def make_requests(inter, items, split, cutoff, cfg, rng):
    """One request per user: predict their last interaction in the window."""
    target = (inter.filter(pl.col("split") == split).group_by("user", maintain_order=True).last()
              .select("user", pl.col("item").alias("target"), pl.col("ts").alias("request_ts")))
    # Same-timestamp interactions are excluded from history: their order is unknown.
    hist = (inter.select("user", "item", "ts").join(target.select("user", "request_ts"), on="user")
            .filter(pl.col("ts") < pl.col("request_ts")).sort("user", "ts", "item")
            .group_by("user", maintain_order=True)
            .agg(pl.len().alias("hist_len"), pl.col("item").tail(cfg["max_history"]).alias("history")))
    req = (target.join(hist, on="user", how="left")
           .with_columns(pl.col("hist_len").fill_null(0).cast(pl.Int64),
                         pl.col("history").fill_null(pl.lit([], dtype=pl.List(pl.Int64))))
           .join(items.select(pl.col("item").alias("target"), "first_seen"), on="target")
           .with_columns((pl.col("first_seen") >= cutoff).alias("new_item"), pl.lit(split).alias("split"),
                         pl.lit(False).alias("simulated"),
                         pl.col("hist_len").map_elements(user_segment, return_dtype=pl.String).alias("segment"))
           .drop("first_seen").sort("user"))
    population = dict(req.group_by("segment").len().sort("segment").iter_rows())
    if cfg["simulate_short_histories"]:
        req = req.filter(pl.col("segment") == "heavy")
    # Cap each segment, and keep weights so overall figures still reflect the population.
    parts = []
    for (_,), g in sorted(req.group_by("segment"), key=lambda kv: kv[0]):
        g = g.sort("user")
        n = min(g.height, cfg["max_requests_per_segment"])
        pick = np.sort(rng.choice(g.height, n, replace=False))
        parts.append(g[pick].with_columns(pl.lit(g.height / n).alias("weight")))
    return pl.concat(parts), population


def add_candidates(req, inter, items, n_candidates, rng):
    order = items.sort("first_seen", "item")
    by_age, seen_ts = order["item"].to_numpy(), order["first_seen"].to_numpy()
    owned = dict(inter.join(req.select("user").unique(), on="user", how="semi").group_by("user").agg("item").iter_rows())
    out, need = [], n_candidates - 1
    for user, target, ts in req.select("user", "target", "request_ts").iter_rows():
        pool = by_age[: np.searchsorted(seen_ts, ts, side="right")]
        banned = set(owned[user])   # includes the target
        if len(pool) < need + len(banned):
            raise ValueError("not enough items for negative sampling")
        neg = []
        while len(neg) < need:
            for i in pool[rng.integers(0, len(pool), need * 2)].tolist():
                if i not in banned:
                    banned.add(i)
                    neg.append(i)
                    if len(neg) == need:
                        break
        cand = np.array([target, *neg])
        out.append(rng.permutation(cand).tolist())   # target position carries no signal
    return req.with_columns(pl.Series("candidates", out, dtype=pl.List(pl.Int64)))


def simulate_short(req, rng):
    """Copies of heavy requests with the history cut short; target and candidates
    are unchanged, so results can be paired with the full-history request."""
    parts = []
    for name, lo, hi in (("cold_sim", 1, 4), ("sparse_sim", 5, 20)):
        k = rng.integers(lo, hi + 1, req.height)
        parts.append(req.with_columns(
            pl.Series("history", [h[-n:] for h, n in zip(req["history"].to_list(), k)], dtype=pl.List(pl.Int64)),
            pl.Series("hist_len", k, dtype=pl.Int64), pl.lit(name).alias("segment"), pl.lit(True).alias("simulated")))
    return pl.concat([req, *parts])


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(cfg, inter, items) -> dict:
    out = cfg["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    inter, items, dropped = index_tables(inter, items)
    inter, t1, t2 = add_split(inter, cfg["val_quantile"], cfg["test_quantile"])
    manifest = {"dataset": cfg["name"], "seed": cfg["seed"], "val_cutoff": t1, "test_cutoff": t2,
                "users": inter["user"].n_unique(), "items": items.height, "interactions": inter.height,
                "interactions_dropped_no_title": dropped,
                "split_sizes": dict(inter.group_by("split").len().sort("split").iter_rows()), "requests": {}}
    inter.write_parquet(out / "interactions.parquet")
    items.write_parquet(out / "items.parquet")
    for n, (split, cutoff) in enumerate(zip(SPLITS, (t1, t2))):
        rng = np.random.default_rng([cfg["seed"], n])
        req, population = make_requests(inter, items, split, cutoff, cfg, rng)
        req = add_candidates(req, inter, items, cfg["n_candidates"], rng)
        if cfg["simulate_short_histories"]:
            req = simulate_short(req, rng)
        req = req.with_row_index("request")
        path = out / f"requests_{split}.parquet"
        req.write_parquet(path)
        manifest["requests"][split] = {
            "users_before_sampling": population,
            "evaluated": dict(req.group_by("segment").len().sort("segment").iter_rows()),
            "evaluated_new_item": int(req.filter(~pl.col("simulated"))["new_item"].sum()),
            "sha256": sha256(path)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
