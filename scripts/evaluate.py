"""Usage: python scripts/evaluate.py <dataset> [val|test]   (default: val)"""
import sys

import polars as pl

from genrec.config import ROOT, load_config
from genrec.eval.harness import evaluate, load_eval
from genrec.rankers.baselines import PopularityRanker, RandomRanker

dataset, split = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "val"
res = evaluate([RandomRanker(), PopularityRanker()], load_eval(load_config(dataset), split), baseline="popularity")
out = ROOT / "reports" / "results" / f"{dataset}_{split}_baselines.csv"
res.write_csv(out, float_precision=5)
with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=4, tbl_formatting="ASCII_MARKDOWN", tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
    print(res)
