"""HW3-protocol CLAP (course checkpoint music_audioset_epoch_15_esc_90.14.pt) for study10s gen10 output folders.

Same audio preparation and scoring as HW3/scripts/run_clap.py:
  float WAV; stereo mean; subtract DC; torchaudio resample to 48 kHz; first 10 s (a 10-s clip is used whole);
  laion_clap HTSAT-base, fusion=False; L2-normalised audio and text embeddings; score = cosine (not x100).
Differences from run_clap.py, all recorded in contract.json:
  * input = a gen10 arm folder (<id>_k<k>.wav + .json sidecar) instead of a HW3 run folder;
  * captions come from the gradient_eval prompt manifest (the dev panel is a subset of it);
  * device is chosen by --device (the login node has no GPU; CPU is the default here).
Resumable: per-clip rows are appended to scores.jsonl; a changed contract refuses to continue.
Output for eval10.py --hw3-clap-csv: clap_hw3.csv with columns example_id,k,value.
usage: python clap_hw3_10s.py --clips ARM_DIR --manifest gradient_eval.json --ckpt CKPT --out DIR [--device cpu]"""
import argparse, csv, hashlib, json, os, time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")
CKPT_SHA = None   # filled from the file; the HF revision is pinned by the path the caller passes


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if "frozen_candidate_list" in a.manifest:
        raise SystemExit("refused: frozen holdout manifest")
    import numpy as np, soundfile as sf, torch, torchaudio, laion_clap
    clips, out = Path(a.clips), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    rows = man if isinstance(man, list) else man.get("prompts", man.get("items", []))
    cap = {str(r.get("example_id", r.get("id"))): r.get("caption", r.get("text")) for r in rows}
    items = []
    for j in sorted(clips.glob("*.json")):
        m = json.loads(j.read_text())
        w = j.with_suffix(".wav")
        if "example_id" not in m or not w.is_file():
            continue
        eid, k = str(m["example_id"]), int(m.get("k", m.get("candidate", 0)))
        if eid not in cap or not cap[eid]:
            raise SystemExit(f"no caption for a clip in {clips}")
        items.append((eid, k, w))
    contract = {"protocol": "HW3/scripts/run_clap.py audio preparation and cosine", "device": a.device,
                "checkpoint_sha256": sha(a.ckpt), "checkpoint_name": Path(a.ckpt).name,
                "architecture": "HTSAT-base / roberta, fusion=False", "source_sha256": sha(__file__),
                "manifest_sha256": sha(a.manifest),
                "audio_hashes": {f"{e}_k{k}": sha(w) for e, k, w in items}}
    cpath = out / "contract.json"
    if cpath.exists() and json.loads(cpath.read_text()) != contract:
        raise SystemExit("evaluator contract changed; use a new output directory")
    cpath.write_text(json.dumps(contract, indent=1))
    done = {}
    sp = out / "scores.jsonl"
    if sp.exists():
        for line in sp.read_text().splitlines():
            r = json.loads(line); done[(r["example_id"], r["k"])] = r
    todo = [x for x in items if (x[0], x[1]) not in done]
    t0 = time.perf_counter()
    if todo:
        torch.manual_seed(0); np.random.seed(0)
        model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device=a.device).eval()
        model.load_ckpt(str(a.ckpt), verbose=False)
        with torch.inference_mode():
            for eid, k, w in todo:
                audio, sr = sf.read(w, dtype="float32", always_2d=True)
                x = torch.from_numpy(audio).mean(dim=1)
                x = x - x.mean()
                x = torchaudio.functional.resample(x, sr, 48000)[:480000].unsqueeze(0).to(a.device)
                ae = model.get_audio_embedding_from_data(x, use_tensor=True).float()
                te = model.get_text_embedding([cap[eid]], use_tensor=True).float()
                if not torch.isfinite(ae).all() or not torch.isfinite(te).all():
                    raise SystemExit("nonfinite embedding")
                ae = torch.nn.functional.normalize(ae, dim=-1); te = torch.nn.functional.normalize(te, dim=-1)
                r = {"example_id": eid, "k": k, "value": float((ae * te).sum())}
                done[(eid, k)] = r
                with sp.open("a") as f:
                    f.write(json.dumps(r) + "\n")
    with (out / "clap_hw3.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["example_id", "k", "value"])
        for eid, k, _ in items:
            wr.writerow([eid, k, done[(eid, k)]["value"]])
    v = np.array([done[(e, k)]["value"] for e, k, _ in items])
    summ = {"count": len(items), "mean": float(v.mean()) if len(v) else None,
            "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "seconds": time.perf_counter() - t0,
            "label": "HW3-protocol CLAP, music_audioset checkpoint"}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
