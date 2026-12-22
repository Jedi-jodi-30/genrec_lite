import json,random,time,urllib.request,statistics as s
W="Dark Silent Golden Lost Broken Winter Iron Hidden Last Crimson River Garden Empire Station Letter Shadow Harbor Mirror Kingdom Road".split()
G="Drama Comedy Action Thriller Romance Sci-Fi Horror Animation".split()
r=random.Random(0)
item=lambda:f"The {r.choice(W)} {r.choice(W)} ({r.randint(1950,2000)}) {r.choice(G)}, {r.choice(G)}"
def call(p):
    b=json.dumps(dict(model="llama3.2:3b",prompt=p,raw=True,stream=False,keep_alive="5m",options=dict(num_predict=1,num_ctx=4096,temperature=0))).encode()
    t=time.perf_counter()
    d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate",b,{"Content-Type":"application/json"}),timeout=300))
    return (time.perf_counter()-t)*1e3,d["prompt_eval_count"],d.get("prompt_eval_duration",0)/1e6
def prompt(n):
    # random id first defeats prefix caching
    return f"User {r.random()}\nHistory:\n"+"\n".join(item() for _ in range(20))+"\nCandidates:\n"+"\n".join(f"{i}. {item()}" for i in range(n))+"\nBest candidate:"
for _ in range(3): call(prompt(100))
for n in (100,30,20):
    x=[call(prompt(n)) for _ in range(30)]
    w=sorted(a[0] for a in x)
    print(f"cands={n} tokens~{s.mean(a[1] for a in x):.0f} wall p50={s.median(w):.0f}ms p95={w[28]:.0f}ms prefill p50={s.median(a[2] for a in x):.0f}ms",flush=True)
