"""Score every ranker on the same frozen requests and report per segment."""
import json
from dataclasses import dataclass

import numpy as np
import polars as pl

from genrec.data.build import sha256
from genrec.eval.metrics import bootstrap_ci, ranking_metrics, top_k


@dataclass
class EvalData:
    requests: pl.DataFrame
    items: pl.DataFrame
    past: pl.DataFrame          # interactions before the window opens: all a ranker may fit on
    popularity: np.ndarray      # interaction count per item in `past`

    @property
    def candidates(self) -> np.ndarray:
        return np.array(self.requests["candidates"].to_list())


def load_eval(cfg, split: str) -> EvalData:
    out = cfg["out_dir"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    path = out / f"requests_{split}.parquet"
    if sha256(path) != manifest["requests"][split]["sha256"]:
        raise RuntimeError(f"{path.name} differs from the manifest; rebuild the data")
    items = pl.read_parquet(out / "items.parquet")
    past = pl.read_parquet(out / "interactions.parquet").filter(pl.col("ts") < manifest[f"{split}_cutoff"])
    pop = np.bincount(past["item"].to_numpy(), minlength=items.height)
    return EvalData(pl.read_parquet(path), items, past, pop)


def segment_masks(req: pl.DataFrame) -> dict:
    """Simulated requests are reported on their own and never pooled."""
    seg, real = req["segment"].to_numpy(), ~req["simulated"].to_numpy()
    masks = {"overall": real}
    masks |= {s: seg == s for s in ("no_history", "cold", "sparse", "heavy", "cold_sim", "sparse_sim")}
    new = req["new_item"].to_numpy()
    masks |= {"new_items": real & new, "known_items": real & ~new}
    return {k: m for k, m in masks.items() if m.any()}


def evaluate(rankers, data: EvalData, baseline: str | None = None, k: int = 10, n_boot: int = 1000) -> pl.DataFrame:
    """Rankers need `.name` and `.score(data) -> array [requests, candidates]`."""
    cand, target = data.candidates, data.requests["target"].to_numpy()
    w = data.requests["weight"].to_numpy()
    # Long tail: everything outside the most popular 20% of the catalogue.
    head = np.argsort(-data.popularity, kind="stable")[: int(0.2 * len(data.popularity))]
    is_tail = np.ones(len(data.popularity), bool)
    is_tail[head] = False
    metrics, tops = {}, {}
    for r in rankers:
        s = np.asarray(r.score(data), dtype=float)
        metrics[r.name], tops[r.name] = ranking_metrics(s, cand, target, k), top_k(s, cand, k)
    head_metric, rows = f"ndcg@{k}", []
    for seg, m in segment_masks(data.requests).items():
        for name, vals in metrics.items():
            row = {"segment": seg, "ranker": name, "requests": int(m.sum())}
            for metric, x in vals.items():
                if metric == head_metric:
                    row[metric], row["ci_low"], row["ci_high"] = bootstrap_ci(x[m], w[m], n_boot)
                else:
                    row[metric] = float(np.average(x[m], weights=w[m]))
            if baseline:
                d = vals[head_metric][m] - metrics[baseline][head_metric][m]
                row["gain"], row["gain_low"], row["gain_high"] = bootstrap_ci(d, w[m], n_boot)
            top = tops[name][m]
            row["coverage"] = len(np.unique(top)) / len(np.unique(cand[m]))
            row["tail_share"] = float(np.average(is_tail[top].mean(1), weights=w[m]))
            rows.append(row)
    return pl.DataFrame(rows)
