# usage: python -I overlap.py split_manifest.json [name=list.csv ...]  (CSV needs caption/ytid columns)
import sys,json,csv,re,itertools
norm=lambda s:" ".join((s or "").lower().split())
tok=lambda s:frozenset(re.findall(r"\w+",norm(s)))
P=json.load(open(sys.argv[1],encoding="utf-8"))["pairs"]
S={}
for p in P:
    k="m3_"+("fit_"+p["split"] if p["split"]!="test" else "test_"+p["dataset"])
    if norm(p["prompt"]): S.setdefault(k,set()).add(norm(p["prompt"]))
S["m3_fit_all"]=S["m3_fit_train"]|S["m3_fit_validation"]
ids={}
for a in sys.argv[2:]:
    n,f=a.split("=",1); R=list(csv.DictReader(open(f,encoding="utf-8")))
    S[n]={norm(r["caption"]) for r in R}; ids[n]={r["ytid"] for r in R}
def cmp(a,b):
    A,B=S[a],S[b]; TB=[tok(x) for x in B]; mx=0; near=0
    for x in A:
        t=tok(x); m=max((len(t&u)/len(t|u) for u in TB if t|u),default=0); mx=max(mx,m); near+=m>=0.8
    print(a,len(A),b,len(B),"exact",len(A&B),"near>=0.8",near,"maxJ",round(mx,3), "ytid" if a in ids and b in ids else "", len(ids[a]&ids[b]) if a in ids and b in ids else "")
for k in S: print(k,len(S[k]))
cmp("m3_fit_train","m3_fit_validation")
for k in [k for k in S if k.startswith("m3_test")]: cmp("m3_fit_all",k)
ours=list(ids)
for n in ours: cmp(n,"m3_fit_all")
for a,b in itertools.combinations(ours,2): cmp(a,b)
