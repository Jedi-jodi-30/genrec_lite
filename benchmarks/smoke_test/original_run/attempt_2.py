import json,random,time,urllib.request,statistics as s
W="Dark Silent Golden Lost Broken Winter Iron Hidden Last Crimson River Garden Empire Station Letter Shadow Harbor Mirror Kingdom Road".split()
G="Drama Comedy Action Thriller Romance Sci-Fi Horror Animation".split()
r=random.Random(0)
item=lambda:f"The {r.choice(W)} {r.choice(W)} ({r.randint(1950,2000)}) {r.choice(G)}, {r.choice(G)}"
def call(p):
    b=json.dumps(dict(model="llama3.2:3b",prompt=p,raw=True,stream=False,keep_alive="5m",options=dict(num_predict=1,num_ctx=4096,temperature=0))).encode()
    t=time.perf_counter()
    d=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/generate",b,{"Content-Type":"application/json"}),timeout=20))
    return (time.perf_counter()-t)*1e3,d["prompt_eval_count"],d.get("prompt_eval_duration",0)/1e6
def prompt(n):
    # random id first defeats prefix caching
    return f"User {r.random()}\nHistory:\n"+"\n".join(item() for _ in range(20))+"\nCandidates:\n"+"\n".join(f"{i}. {item()}" for i in range(n))+"\nBest candidate:"

import urllib.error
def safe(n):
    try: return call(prompt(n))
    except urllib.error.HTTPError as e: print("ERR",n,e.code,e.read()[:300],flush=True)
    except Exception as e: print("ERR",n,repr(e)[:200],flush=True)
T0=time.perf_counter()
for n in (20,30,100):
    warm=[safe(n) for _ in range(2)]
    print("warmup",n,[round(a[0]) if a else None for a in warm],flush=True)
    x=[];errs=0;t=time.perf_counter()
    while len(x)<40 and errs<2 and time.perf_counter()-t<15 and time.perf_counter()-T0<75:
        a=safe(n)
        if a: x.append(a)
        else: errs+=1
    if x:
        w=sorted(a[0] for a in x)
        print(f"cands={n} n={len(x)} errs={errs} tokens~{s.mean(a[1] for a in x):.0f} wall p50={s.median(w):.0f} p95={w[min(len(w)-1,int(.95*len(w)))]:.0f} max={w[-1]:.0f} prefill p50={s.median(a[2] for a in x):.0f} ms",flush=True)
