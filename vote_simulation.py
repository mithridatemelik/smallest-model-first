import random
random.seed(7)
def step(p,k):
    # first-to-ahead-by-k voting on one step; returns (correct?, samples used)
    lead=0; n=0
    while abs(lead)<k:
        lead += 1 if random.random()<p else -1
        n+=1
    return lead>0, n
def run(n_steps,p,k,trials=20000):
    ok=0; calls=0
    for _ in range(trials):
        good=True
        for _ in range(n_steps):
            if k==0:
                c=random.random()<p; s=1
            else:
                c,s=step(p,k)
            calls+=s
            if not c: good=False
        ok+=good
    return ok/trials, calls/trials
N=40
for p in (0.90,0.80):
    print("per-step accuracy",p)
    for k in (0,2,3,4):
        succ,calls=run(N,p,k)
        print(f"  vote k={k}: task success {succ*100:5.1f}%  small-model calls {calls:6.1f}")
