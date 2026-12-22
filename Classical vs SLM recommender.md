# Case study: do LLMs earn their cost in recommendation?

Dec 21, 2026 · @Jeevan

This engineering case study tests whether an LLM ranker improves recommendations enough to justify its extra cost and complexity. It ends with a measured, per-segment verdict (adopt, route or reject), not an opinion.

## Objective

**Research question.** For which users and items does Llama 3.2 3B as a ranker beat a tuned LightGBM ranker by enough to pay for its serving cost and engineering overhead?

**Problem.** Netflix’s GenRec replaced thousands of hand-engineered ranking features with an LLM that reads user history as text ([a LinkedIn summary of Netflix’s GenRec paper](https://www.linkedin.com/in/yunusskaratas)). Teams now ask whether LLM-based ranking is worth its inference cost outside Netflix’s scale.

**Hypothesis.** An SLM reranker beats a strong classical ranker on sparse and cold-start users and new items, and roughly ties it on heavy users at a much higher cost per request.

**Audience.** Hiring managers for applied ML, AI engineering and forward-deployed roles who judge cost-aware design decisions.

**Non-goals.**

- No conclusion fixed in advance: “not worth it” is a valid, publishable result
- No generative recommendation (token-by-token titles); the SLM scores candidates only
- No production-scale traffic; costs are measured and then projected

**Key assumption: the SLM stands in for LLMs.** Llama 3.2 3B, run offline on local hardware, serves as a proxy for LLM-based rankers in general. Actual cost, latency and complexity depend on the model size chosen, the hardware and whether the model is self-hosted or called through an API.

- Larger models (8B, 70B and above) are likely to cost more per request and may also gain more quality, so the verdict here holds for small models only.
- To let readers scale the results, report compute per request (tokens in, GPU-ms) alongside the ₹ figures.
- Optional: spot-check a larger model (for example Llama 3.1 8B) on a 5% sample of users to show which way quality and cost move as size grows.

## Data used

Two public datasets, both with timestamps and item text, so the SLM has something to read and splits can respect time.

| Dataset | Why it is here | Text the SLM reads |
| --- | --- | --- |
| MovieLens-1M + TMDB metadata | Standard benchmark; reviewers recognise it. Every user has at least 20 ratings, so it has no true cold-start users | Title, genres, year, short overview |
| Amazon Reviews 2023 (Video Games) | Sparse, long-tail, many new items: the SLM’s best case, and the source of the real cold-start results. Smaller than Books, so it suits a 16 GB machine | Title, category path, description, review snippets |

**Split.** Two global time cutoffs per dataset: train on everything before the first, validate between the two, test after the second. Each test user’s target is their last interaction in the test window, and their history is everything they did before it. Per-user leave-last-out is avoided because one user’s training data can postdate another user’s test item, and it gives no shared window in which an item counts as new.

**Segments.** Every metric is reported per segment, because the routing rule comes from these. User segments count the interactions available at request time:

- Cold-start users: fewer than 5 interactions
- Sparse users: 5 to 20 interactions
- Heavy users: more than 20 interactions
- New items: first seen in the test window

On MovieLens, the cold-start and sparse segments are simulated by truncating user histories. They are labelled as simulated and never pooled with the Amazon results.

**Candidates.** Every ranker scores the same frozen candidate lists. Two sets answer different questions and are reported separately:

- **Ranker comparison:** the true item plus 99 sampled negatives, so differences come only from ranking.
- **End to end:** the two-tower model’s actual top 100. If retrieval misses the true item, that counts as a miss for every ranker.

## Architecture

Both rankers share one retrieval stage, and a router sends each request to the cheaper model unless the user’s history is short or many of the candidates are new.

*Diagram: If the SLM pays off only for sparse users, a router sends them to it (hybrid serving path · retrieval, router, two rankers, evaluation)*

User request · user + context\
Candidate retrieval · two-tower, top 100\
Router · history under N, or new-item share over M?\
yes\
no\
SLM reranker · Llama 3.2 3B, LoRA-tuned · scoring head over 100\
LightGBM ranker · hand-built features · tuned baseline\
Top 10 to user · latency and cost logged\
logs\
Evaluation harness · NDCG@10 per segment · p95 latency, ₹ per 1,000

- **Retrieval:** a two-tower model returns 100 candidates per user. The item tower reads text features as well as IDs, so it can retrieve new items, and the user tower is built from history, so it can handle new users. It is shared, so the rankers differ only in how they score.
- **Classical ranker:** LightGBM LambdaRank on engineered features (recency, genre affinity, popularity), plus SASRec as a sequence baseline.
- **SLM reranker:** Llama 3.2 3B, fine-tuned with LoRA. User history and item metadata go in as text, and a scoring head scores all 100 candidates in one forward pass, the same approach as GenRec.
- **Router:** uses two signals, the user’s history length (threshold N) and the share of new items among the candidates (threshold M). Both are set on validation results, not chosen in advance.
- **Serving:** FastAPI on a single local GPU, with a 4-bit quantised SLM. Every request logs latency and token count, which feed the cost projection.

**Hardware limits.** Everything runs on one laptop: RTX 5050 with 8 GB of GPU memory, and 16 GB of RAM. This shapes the design:

- Fine-tuning uses QLoRA (4-bit), batch size 1, gradient checkpointing and a sample of training users.
- Candidates are described by title, genre and year only. Longer descriptions are limited to recent history and the prompt ablation.
- Ollama covers latency tests and an untuned SLM baseline. Fine-tuning and the scoring head need PyTorch and the original weights.

**Control arm.** LightGBM plus item embeddings that Llama 3.2 3B generates offline from item text, with no LLM call per request. If this arm captures most of the SLM’s gain, the LLM is worth using offline but not in the request path. That is the cheapest answer to the case study’s question.

## Success metrics

Quality alone does not decide a production system, so each model is scored on four axes, per segment.

| Axis | Metric | Why it matters |
| --- | --- | --- |
| Ranking quality | NDCG@10 (headline), Recall@10, MRR | Rewards putting the right item near the top; the other two confirm the result from different angles |
| Full-catalogue check | NDCG@10 of the classical model over the full catalogue | Scores on 100 sampled candidates run high; this shows by how much |
| Beyond accuracy | Catalogue coverage, long-tail share of the top 10 | Catches an SLM that leans on popular titles |
| Data efficiency | NDCG@10 at 5%, 25%, 50%, 100% of the SLM’s training sample, with LightGBM trained on the same subsets | Tests the claim that LLM rankers need far less labelled data |
| Latency | p50 and p95 ms per request, on stated hardware | Decides whether the SLM can sit in the request path |
| Cost | ₹ per 1,000 requests, projected to 1M requests a day | Turns a quality gain into a business decision |
| Complexity | GPU serving, retraining hours, prompt versions to maintain, new failure modes | The cost a benchmark never shows |

**Project succeeds when** every segment gets a verdict from the decision framework below, with its quality gain, cost and complexity attached.

## Decision framework

The LLM is justified for a segment only when its quality gain pays for its extra cost and complexity. Each segment goes through four steps:

1. Measure the gain: NDCG@10 of the SLM minus LightGBM, with confidence intervals from bootstrapping over users.
2. Check the control arm: how much of that gain LightGBM with offline LLM embeddings already captures.
3. Price the gap: extra ₹ per 1,000 requests, plus engineering overhead in person-weeks per quarter.
4. State the value assumption: what a 1% NDCG lift is worth in engagement. Show the verdict at low, mid and high values, since this number is not public.

| Outcome | Verdict | Recommendation |
| --- | --- | --- |
| Control arm matches the SLM | LLM useful offline only | Keep LightGBM; add LLM item embeddings |
| SLM wins only on cold-start and new items | Justified for a slice | Hybrid router, as in the architecture above |
| SLM wins broadly and clearly | Justified broadly | Invest in serving, or distil into a cheaper ranker |
| Gains fall inside the noise | Not justified | Stay classical; publish the negative result |

## Core issues to highlight

These are the points the write-up should lead with. They show judgment, which is what reviewers are looking for.

1. **Quality vs cost.** Report the NDCG gain next to the cost increase it takes. A 2% lift that costs 30x more is a finding to state, not something to hide.
2. **Where the SLM wins.** Expect the gain to sit in cold-start users and new items. Show the gap per segment, not one averaged number that blurs it.
3. **Latency budget.** An untuned 4-bit SLM already breaks a 100 ms budget (see the smoke test below), and cutting to 20 candidates does not fix it. Show what each remedy buys: caching user prompts, shorter prompts, a faster serving engine, a smaller model.
4. **Fair baseline.** A weak baseline makes any LLM look good. Tune LightGBM and SASRec properly and report their settings. The offline-embedding control arm is part of this: it tests the LLM’s value without per-request inference.
5. **No leakage.** Splits are time-based. Check that the base SLM has not memorised MovieLens ratings, and say how you checked.
6. **Feature engineering moves into prompt design.** Text serialisation of history (order, length, which fields) becomes the new tuning surface. Run an ablation on it.
7. **Failure modes.** Show the SLM favouring popular titles, being sensitive to prompt wording, or drifting with catalogue changes, where you find it.
8. **The verdict.** End with a per-segment verdict from the decision framework and the architecture it implies, not with “it depends”.

## Deliverables and milestones

The plan is four weeks part-time, with each week ending in something publishable.

| Week | Milestone | Output |
| --- | --- | --- |
| 1 | Data, splits, segments, evaluation harness, classical baselines, control arm | Baseline and control-arm NDCG per segment |
| 2 | Llama 3.2 3B reranker fine-tuned with LoRA | Quality comparison, prompt ablation and data-efficiency curve |
| 3 | Serving, latency and cost benchmark, hybrid router | p95 latency, ₹ per 1,000 requests, routing threshold |
| 4 | Write-up, demo endpoint, repo clean-up | Case-study write-up with per-segment verdict, decision chart, public repo |

## Latency smoke test

An early test on 21 December 2026 shows that Llama 3.2 3B misses a 100 ms p95 budget on this hardware, even with 20 candidates.

| Candidates | Tokens per request | p50 | p95 | Prompt processing only, p50 | Requests |
| --- | --- | --- | --- | --- | --- |
| 100 | ~1,600 | 488 ms | 562 ms | 349 ms | 31 |
| 30 | ~654 | 209 ms | 245 ms | 152 ms | 40 |
| 20 | ~519 | 173 ms | 219 ms | 119 ms | 40 |

**Setup.** Ollama 0.40.24 running `llama3.2:3b` (Q4_K_M) on the RTX 5050 laptop GPU, on mains power. Prompts used synthetic titles and 20 history items, sent one at a time with no reuse of cached prompts. The model was already loaded; the first request after a load took about 6 seconds.

**Limits.** This measures speed, not ranking quality. The samples are small, so p95 is approximate. The final benchmark uses the fine-tuned model with its scoring head and real prompts.

**Decision.** Keep 3B for the quality comparison, since it is the research question, and report latency as a finding.

**Open question:** if 3B wins on a segment, can prompt caching, a faster serving engine, Llama 3.2 1B or distillation keep that gain within the latency budget?
