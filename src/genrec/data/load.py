"""Turn raw files into two tables shared by all datasets.

interactions: user_id, item_id, rating, ts (seconds)
items:        item_id, title, genres (list), year, text
"""
import gzip
import json
import re
import zipfile

import polars as pl

ITEM_SCHEMA = {"item_id": pl.String, "title": pl.String, "genres": pl.List(pl.String),
               "year": pl.Int32, "text": pl.String}


def load_movielens(raw_dir):
    with zipfile.ZipFile(raw_dir / "ml-1m.zip") as z:
        ratings = z.read("ml-1m/ratings.dat").decode("latin-1").splitlines()
        movies = z.read("ml-1m/movies.dat").decode("latin-1").splitlines()
    u, i, r, t = zip(*(line.split("::") for line in ratings))
    inter = pl.DataFrame({"user_id": u, "item_id": i, "rating": r, "ts": t}).with_columns(
        pl.col("rating").cast(pl.Float32), pl.col("ts").cast(pl.Int64))
    rows = []
    for line in movies:
        item, title, genres = line.split("::")
        m = re.search(r"\((\d{4})\)\s*$", title)
        g = genres.split("|")
        rows.append((item, title, g, int(m[1]) if m else None, f"{title} | {', '.join(g)}"))
    return inter, pl.DataFrame(rows, schema=ITEM_SCHEMA, orient="row")


def load_amazon(raw_dir):
    inter = pl.read_csv(raw_dir / "Video_Games.csv.gz").select(
        pl.col("user_id"), pl.col("parent_asin").alias("item_id"),
        pl.col("rating").cast(pl.Float32), pl.col("timestamp").cast(pl.Int64) // 1000)
    inter = inter.rename({"timestamp": "ts"})
    rows = []
    with gzip.open(raw_dir / "meta_Video_Games.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            # average_rating, rating_number and price are crawl-time values. They
            # contain information from after the test cutoff, so they are not kept.
            title = (d.get("title") or "").strip()
            cats = d.get("categories") or []
            desc = " ".join(d.get("description") or [])[:300]
            text = " | ".join(x for x in (title, " > ".join(cats), desc) if x)
            rows.append((d["parent_asin"], title, cats, None, text))
    items = pl.DataFrame(rows, schema=ITEM_SCHEMA, orient="row").unique("item_id", keep="first", maintain_order=True)
    return inter, items


LOADERS = {"ml-1m": load_movielens, "amazon-video-games": load_amazon}
