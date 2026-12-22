"""Latency smoke test: can llama3.2:3b in Ollama score candidate lists within 100 ms?

Synthetic titles, 20 history items, one request at a time, one output token.
Each prompt starts with a random id so Ollama cannot reuse a cached prompt.
Saves every raw timing to results/. Needs only Python and a running Ollama.

Usage: python benchmarks/smoke_test/smoke_test.py [--seconds-per-size 15]
"""
import argparse
import json
import platform
import random
import statistics
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path

URL, MODEL, BUDGET_MS = "http://127.0.0.1:11434", "llama3.2:3b", 100
WORDS = "Dark Silent Golden Lost Broken Winter Iron Hidden Last Crimson River Garden Empire Station Letter Shadow Harbor Mirror Kingdom Road".split()
GENRES = "Drama Comedy Action Thriller Romance Sci-Fi Horror Animation".split()
rng = random.Random(0)


def item():
    return f"The {rng.choice(WORDS)} {rng.choice(WORDS)} ({rng.randint(1950, 2000)}) {rng.choice(GENRES)}, {rng.choice(GENRES)}"


def prompt(n):
    history = "\n".join(item() for _ in range(20))
    candidates = "\n".join(f"{i}. {item()}" for i in range(n))
    return f"User {rng.random()}\nHistory:\n{history}\nCandidates:\n{candidates}\nBest candidate:"


def get(path, body=None):
    req = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def call(n):
    body = dict(model=MODEL, prompt=prompt(n), raw=True, stream=False, keep_alive="5m",
                options=dict(num_predict=1, num_ctx=4096, temperature=0))
    t = time.perf_counter()
    d = get("/api/generate", body)
    return dict(wall_ms=(time.perf_counter() - t) * 1e3, prefill_ms=d["prompt_eval_duration"] / 1e6,
                tokens=d["prompt_eval_count"], cached_tokens=d.get("prompt_eval_cached_count"))


def gpu():
    q = "name,driver_version,memory.used,power.draw,clocks.sm,temperature.gpu,pstate"
    return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


def on_mains():
    if platform.system() != "Windows":
        return None
    import ctypes
    buf = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(buf)
    return {0: False, 1: True}.get(buf[0])


ap = argparse.ArgumentParser()
ap.add_argument("--seconds-per-size", type=float, default=15)
args = ap.parse_args()
out = dict(started=datetime.now().isoformat(timespec="seconds"), model=MODEL, ollama=get("/api/version")["version"],
           on_mains_power=on_mains(), gpu_before=gpu(), budget_ms=BUDGET_MS, sizes=[])
first = call(20)
out["first_request_ms"] = first["wall_ms"]
print(f"mains power: {out['on_mains_power']} | first request: {first['wall_ms']:.0f} ms")
for n in (100, 30, 20):
    for _ in range(2):
        call(n)
    raw, t = [], time.perf_counter()
    while time.perf_counter() - t < args.seconds_per_size:
        raw.append(call(n))
    wall = [r["wall_ms"] for r in raw]
    row = dict(candidates=n, requests=len(raw), tokens_mean=statistics.mean(r["tokens"] for r in raw),
               p50_ms=statistics.median(wall), p95_ms=statistics.quantiles(wall, n=20, method="inclusive")[18],
               prefill_p50_ms=statistics.median(r["prefill_ms"] for r in raw), gpu_after=gpu(), raw=raw)
    row["within_budget"] = row["p95_ms"] <= BUDGET_MS
    out["sizes"].append(row)
    print(f"{n:>3} candidates | {len(raw):>3} requests | {row['tokens_mean']:.0f} tokens | p50 {row['p50_ms']:.0f} | "
          f"p95 {row['p95_ms']:.0f} | prompt processing p50 {row['prefill_p50_ms']:.0f} ms | within budget: {row['within_budget']}", flush=True)
path = Path(__file__).parent / "results" / f"{datetime.now():%Y%m%d-%H%M%S}.json"
path.parent.mkdir(exist_ok=True)
path.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("saved", path.name)
