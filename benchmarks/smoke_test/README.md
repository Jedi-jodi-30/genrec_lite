# Latency smoke test

**Llama 3.2 3B misses a 100 ms p95 budget on this laptop, even with 20 candidates.** Two runs agree.

| Candidates | Tokens | First run p50 / p95 | Repeat run p50 / p95 | Requests (first, repeat) |
| --- | --- | --- | --- | --- |
| 100 | 1,600 | 488 / 562 ms | 501 / 555 ms | 31, 30 |
| 30 | 654 | 209 / 245 ms | 205 / 253 ms | 40, 71 |
| 20 | 519 | 173 / 219 ms | 173 / 209 ms | 40, 85 |

Setup: Ollama 0.40.24, `llama3.2:3b` (Q4_K_M), RTX 5050 Laptop GPU (8 GB), mains power, 21 December 2026.

## Run it

With Ollama running and nothing else using the GPU (about a minute):

    python benchmarks/smoke_test/smoke_test.py

## Files

- `smoke_test.py`: the reproducible version. Writes every raw timing to `results/`.
- `results/`: raw data from the repeat run, including power source and GPU state.
- `original_run/attempt_1_crashed.py`: the first attempt. Ollama crashed with a CUDA memory error, so it gave no timings; see `attempt_1_ollama_log_excerpt.txt`. The cause is unknown and it has not recurred.
- `original_run/attempt_2.py`: the first run in the table. `attempt_2_output.txt` is its terminal output, copied by hand because the script did not save it. `attempt_2_gpu.csv` is the GPU log.

## Limits

- Speed only: prompts use made-up titles, so this says nothing about ranking quality.
- Samples are small, so p95 is approximate.
- The model is untuned and generates one token. The final ranker will use a scoring head and may differ.
- Times exclude loading. The first request after a load took 6 to 9 seconds.
