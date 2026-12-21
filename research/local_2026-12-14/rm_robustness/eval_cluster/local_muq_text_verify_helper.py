"""Local (laptop CPU) MuQ-MuLan text embeddings for the 24 fact_s46 panel captions, same pinned model and the same
loading fallback as local eval_std/extract.py Muq; uploaded to the cluster only for the text-tower consistency check."""
import csv, json, os, sys
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(4)
B = Path(sys.argv[1]); out = Path(sys.argv[2])
ids = sorted({r["example_id"] for r in csv.DictReader(open(B / "fairness_panel_2026-12-14/audio_tmp/manifest_fact_s46.csv", encoding="utf-8"))})
cap = {r["example_id"]: r["caption"] for r in json.load(open(B / "gcca_experiment/data/manifests/prompts/gradient_eval.json", encoding="utf-8"))}
from muq import MuQMuLan
from huggingface_hub import hf_hub_download
ID, REV = "OpenMuQ/MuQ-MuLan-large", "2e01c796b71dca71b45251384c04cd7b237c9020"
try:
    m = MuQMuLan.from_pretrained(ID, revision=REV)
except TypeError:
    cfg = json.loads(Path(hf_hub_download(ID, "config.json", revision=REV, local_files_only=True)).read_text())
    m = MuQMuLan(config=cfg)
    sd = torch.load(hf_hub_download(ID, "pytorch_model.bin", revision=REV, local_files_only=True), map_location="cpu")
    mi, un = m.load_state_dict(sd, strict=False); assert not mi and not un
m = m.eval()
res = {}
with torch.no_grad():
    for i in ids:
        res[i] = m(texts=[cap[i]]).float()[0].numpy()
np.savez(out, **res)
print(len(res), "text embeddings; missing captions:", sum(i not in cap for i in ids))
