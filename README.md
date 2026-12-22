# genrec_lite

Do LLM rankers beat LightGBM by enough to justify their cost? A per-segment answer on MovieLens-1M and Amazon Reviews 2023 (Video Games). The full design is in [the case study](Classical%20vs%20SLM%20recommender.md).

**Status:** data pipeline, evaluation harness and latency smoke test are done. Retrieval, LightGBM, SASRec and the SLM ranker are not built yet.

## Setup (Windows, Git Bash)

    python -m venv .venv
    .venv/Scripts/python -m pip install -e ".[dev]"

## Run

    .venv/Scripts/python scripts/build_data.py ml-1m
    .venv/Scripts/python scripts/build_data.py amazon-video-games
    .venv/Scripts/python scripts/evaluate.py amazon-video-games val
    .venv/Scripts/python -m pytest

The build downloads missing raw files (about 220 MB in total) and writes to `data/`, which is not committed. Use `val` while developing and keep `test` for final results.

## Layout

- `configs/`: one file per dataset
- `src/genrec/data/`: download, load, split, segments and frozen candidates
- `src/genrec/eval/`: metrics, confidence intervals and the harness
- `src/genrec/rankers/`: random and popularity baselines
- `reports/results/`: result tables
- `benchmarks/smoke_test/`: latency evidence for Llama 3.2 3B

## Adding a ranker

Give it a `name` and a `score(data)` method that returns one score per candidate, shaped `[requests, candidates]`. Fit only on `data.past`, which stops at the cutoff. The harness handles segments, ties, confidence intervals and paired gains.

## Evaluation rules

- Train, validation and test are separated by global time cutoffs. A history holds only interactions strictly before the target.
- Every interaction counts as positive, whatever its rating.
- Each request has the true item plus 99 uniformly sampled items that were already available and that the user never interacts with.
- Segments are capped at 5,000 requests. Overall figures are reweighted to the full population.
- `cold` means 1 to 4 past interactions; users with none are reported as `no_history`.
- MovieLens `cold_sim` and `sparse_sim` are truncated histories and are never pooled.
- Crawl-time Amazon fields (average rating, rating count, price) are excluded because they contain future information.
