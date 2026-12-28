# Validation CLAP (SPEC §4 diagnostic) with the exact Table-1 CLAP protocol of eval.py (same checkpoint, prep, scoring).
import os, sys, csv, json, importlib, statistics as st
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.getcwd())
E = importlib.import_module("eval"); C = E.C
from pathlib import Path
root = os.environ["EXPR4_ROOT"]
cfg = C.load_cfg_cli(root); ec = C.eval_cfg(cfg); cc = ec["clap"]
import torch, laion_clap
torch.set_num_threads(4)
from huggingface_hub import hf_hub_download
ck = Path(hf_hub_download(cc["hf_repo"], cc["checkpoint"], revision=cc["hf_revision"], local_files_only=True))
E._check_weight(ck, cc["sha256"], "CLAP checkpoint")
torch.manual_seed(0)
m = laion_clap.CLAP_Module(enable_fusion=bool(cc["enable_fusion"]), amodel=cc["amodel"], device="cpu").eval(); m.load_ckpt(str(ck), verbose=False)
val = list(csv.DictReader(open(f"{root}/data/val.csv", encoding="utf-8")))
rows = []
with torch.inference_mode():
    tx = {r["sample_id"]: torch.nn.functional.normalize(m.get_text_embedding([r["caption"]], use_tensor=True).float(), dim=-1)[0] for r in val}
    for meth in ("ddpo", "diffusion_nft"):
        for rd in (0, 50, 100, 150, 200):
            for r in val:
                p = Path(f"{root}/runs/{meth}/val/round_{rd:03d}/{r['sample_id']}.wav")
                mono, sr, _ = E.load_mono(p)
                a = m.get_audio_embedding_from_data(E.prepare(mono, sr, int(cc["sample_rate"]), float(cc["seconds"])), use_tensor=True).float()
                a = torch.nn.functional.normalize(a, dim=-1)[0]
                rows.append({"method": meth, "round": rd, "sample_id": r["sample_id"], "clap": float((a * tx[r["sample_id"]]).sum())})
out = Path(f"{root}/eval/val_clap.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method", "round", "sample_id", "clap"]); w.writeheader(); w.writerows(rows)
summ = {f"{x}|{rd}": round(st.mean(r["clap"] for r in rows if r["method"] == x and r["round"] == rd), 4) for x in ("ddpo", "diffusion_nft") for rd in (0, 50, 100, 150, 200)}
json.dump({"protocol": "eval.py extract_clap protocol, CPU", "checkpoint_sha256": cc["sha256"], "n_per_round": len(val), "mean_clap": summ}, open(f"{root}/eval/val_clap_summary.json", "w"), indent=1)
print(json.dumps(summ))
