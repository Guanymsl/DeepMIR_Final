# independent recomputation (does not import the stamped script): pure csv + statistics
import csv, json, sys, math, statistics as st
root, res = sys.argv[1], json.load(open(sys.argv[2]))
def tab(a,s,t): return {r["prompt_id"]:r for r in csv.DictReader(open(f"{root}/P3E_CK_{a}_s{s}_S5/{t}/per_clip_p3.csv",encoding="utf-8",newline=""))}
S=(42,43,44); D={}
for a in ("RPC","R0","R3"):
  for t in ("raw_u200","ema_u200"):
    for c in ("centroid_hz","pc","m3","rolloff85_hz"):
      D[a,t,c]=[]
      for s in S:
        b,x=tab(a,s,"base"),tab(a,s,t); assert set(b)==set(x) and len(b)==20 and all(b[p]["seed"]==x[p]["seed"] for p in b)
        D[a,t,c].append({p:float(x[p][c])-float(b[p][c]) for p in b})
def iv(X):
  P=sorted(X[0]); pm=[st.mean(d[p] for d in X) for p in P]; sm=[st.mean(d.values()) for d in X]; m=st.mean(pm)
  h=2.093024054408263*math.sqrt(st.variance(pm)/20+st.variance(sm)/3); return m,m-h,m+h,sm,sum(v>0 for v in pm)
def diff(A,B): return [{p:a[p]-b[p] for p in a} for a,b in zip(A,B)]
ok=True
def show(n,r,ref=None):
  global ok
  same="" 
  if ref: g=max(abs(r[0]-ref["mean"]),abs(r[1]-ref["lo"]),abs(r[2]-ref["hi"])); ok&=g<1e-6; same=f"  max diff to result file {g:.1e}"
  print(f"{n:34s} {r[0]:+9.3f} [{r[1]:+9.3f}, {r[2]:+9.3f}] seeds {['%+.3f'%x for x in r[3]]} prompts up {r[4]}/20{same}")
pr,ro=res["primary"],res["report_only"]
show("dCentroid RPC raw",iv(D["RPC","raw_u200","centroid_hz"]),pr["d_centroid_hz"])
show("dPC RPC-R0 raw",iv(diff(D["RPC","raw_u200","pc"],D["R0","raw_u200","pc"])),pr["d_pc_minus_R0"])
for c in ("pc","m3","rolloff85_hz"): show("d"+c+" RPC raw",iv(D["RPC","raw_u200",c]),ro["d_"+c])
for a in ("R0","R3"):
  for c in ("centroid_hz","pc","m3","rolloff85_hz"): show(f"d{c} RPC-{a}",iv(diff(D["RPC","raw_u200",c],D[a,"raw_u200",c])),ro.get(f"d_{c}_minus_{a}"))
for a in ("R0","R3"):
  for c in ("centroid_hz","pc","m3","rolloff85_hz"): show(f"d{c} {a} raw",iv(D[a,"raw_u200",c]),ro["controls_already_seen"][a]["d_"+c])
show("dcentroid RPC EMA",iv(D["RPC","ema_u200","centroid_hz"]),ro["ema_u200"]["d_centroid_hz"])
show("dpc RPC-R0 EMA",iv(diff(D["RPC","ema_u200","pc"],D["R0","ema_u200","pc"])),ro["ema_u200"]["d_pc_minus_R0"])
print("ALL MATCH" if ok else "MISMATCH")
