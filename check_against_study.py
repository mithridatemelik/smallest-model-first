import math
rows=[("gpt-4.1-nano",0.4,842,.3571,29,41.9),("gpt-4.1-mini t=1.0",1.6,580,.0040,4,4.9),("gpt-4.1-mini t=0.1",1.6,538,.0022,3,3.5),
("o3-mini low",4.4,535,.0018,3,9.4),("haiku-4.5",5.0,588,.1839,12,71.2),("gpt-oss-20B",0.2,1104,.0358,6,1.7),("qwen-3",0.6,449,.2342,15,11.5),
("deepseek-v3.1",1.7,1004,.0569,6,14.6),("kimi-k2",3.0,925,.0393,6,22.9)]
def calc(q,s,t=0.95):
    p=1-q
    for k in range(1,400):
        P=p**k/(p**k+q**k)
        if s*math.log(P)>=math.log(t): break
    E=(k/(p-q))*(p**k-q**k)/(p**k+q**k)
    return k,E,P**s
S=2**20-1
for n,price,tok,q,kp,cp in rows:
    k,E,ps=calc(q,S)
    cost=S*E*tok*price/1e6
    print(f"{n:20s} k={k:3d} (paper {kp}) calls/step={E:6.2f} cost=${cost/1000:6.1f}K (paper {cp}K)")
print()
for s in (40,1000):
    k,E,ps=calc(.0022,s)
    print(s,k,round(E,3),round(ps,4),"cost",round(s*E*538*1.6/1e6,4),"fable",round(s*538*40/1e6,4))
