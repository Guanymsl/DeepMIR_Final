"""Consistency checks against the existing local values (fact_s46 panel; same WAV files), written to
results/verification.json (no example ids, no captions). Uses the per-clip files of the fact_r0_a6_*_s46 set.

  1. MuQ audio embeddings (full / win) vs local cache (72 clips): relative L2 difference.
  2. MuQ text embeddings vs laptop-computed embeddings of the same 24 captions (verify/local_muq_text_fact_s46.npz),
     and the text similarity recomputed with the laptop text embedding vs ours.
  3. Audiobox CE/CU/PC/PQ vs local cache (72 clips): relative difference per axis.
  4. Signal last1_rel_db / trailing_silence_s (and fade_cancel) vs local cache.
  5. CLAP: (a) reproduce the sidecar definition (transformers laion/clap-htsat-unfused @8fa0f1c6, centre [10, 20) s window and
     the three 10 s windows, mono mean of the 16-bit WAV) for arm A3 and compare with sidecar CLAP_center10s / CLAP_windows;
     (b) CLAP_center10s_music (laion_clap music model) vs the sidecar value: mean difference and Pearson r;
     (c) caption retrieval sanity (24 x 24 similarity, top-1 accuracy, diagonal minus off-diagonal) for MuQ and CLAP music.
  6. Hash of the caption file vs the laptop copy (prefix given as argument).
usage: python verify.py LOCAL_CAPTION_SHA256_PREFIX
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def summ(v):
    v = np.asarray(v, np.float64)
    return {"max": float(v.max()), "median": float(np.median(v)), "n": int(len(v))}


def retrieval(A, T):
    A = A / np.linalg.norm(A, axis=1, keepdims=True)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    S = A @ T.T
    n = len(S)
    off = (S.sum() - np.trace(S)) / (n * (n - 1))
    return {"top1_audio_to_text": float((S.argmax(1) == np.arange(n)).mean()), "chance": 1 / n,
            "diag_mean": float(np.trace(S) / n), "offdiag_mean": float(off)}


def main():
    C.set_threads(2)
    name, d = next((s[0], s[1]) for s in C.discover() if s[0].startswith("fact_r0_a6_"))
    items = C.clips(d)
    pack = np.load(C.CE / "verify/verify_pack_fact_s46.npz")
    out = {"set": "fact_r0_a6_*_s46", "n_clips": len(items)}
    g = lambda a, w, k: C.emb_path(name, a, w.stem, k)  # noqa: E731
    rd = lambda p: json.loads(p.read_text())  # noqa: E731
    # 1 MuQ audio
    rf = [rel(np.load(g(a, w, "muq_full.npy")), pack[f"{a}/{w.name}::muq_full"]) for a, w, _ in items]
    rw = [rel(np.load(g(a, w, "muq_win.npy")), pack[f"{a}/{w.name}::muq_win"]) for a, w, _ in items]
    out["muq_audio_rel_l2"] = {"full": summ(rf), "win": summ(rw), "criterion": "< 1e-3"}
    # 2 MuQ text
    lt = np.load(C.CE / "verify/local_muq_text_fact_s46.npz")
    import extract as E
    mq = E.Muq()
    import torch
    rt, dsim = [], []
    for a, w, sc in items:
        if a != "A3":
            continue
        eid = sc["example_id"]
        with torch.no_grad():
            t = mq.m(texts=[C.caption(eid)]).float()[0].numpy()
        rt.append(rel(t, lt[eid]))
        full = np.load(g(a, w, "muq_full.npy")).astype(np.float64)
        tl = lt[eid].astype(np.float64)
        sim_local_text = float(full @ tl / np.linalg.norm(full) / np.linalg.norm(tl))
        dsim.append(abs(sim_local_text - rd(g(a, w, "muq.json"))["sim_full"]))
    out["muq_text_rel_l2"] = summ(rt)
    out["muq_text_sim_abs_diff_using_laptop_text_emb"] = summ(dsim)
    del mq
    # 3 Audiobox
    ra = np.array([[abs(x - y) / abs(y) for x, y in zip(rd(g(a, w, "audiobox.json"))["scores_CE_CU_PC_PQ"],
                                                         pack[f"{a}/{w.name}::ab_scores"])] for a, w, _ in items])
    out["audiobox_rel_diff"] = {ax: summ(ra[:, i]) for i, ax in enumerate(["CE", "CU", "PC", "PQ"])}
    out["audiobox_rel_diff"]["criterion"] = "< 1e-3"
    # 4 Signal
    sg = {f: [abs(rd(g(a, w, "signal.json"))[f] - float(pack[f"{a}/{w.name}::sig_{f}"])) for a, w, _ in items]
          for f in ("last1_rel_db", "trailing_silence_s", "body_db", "last1_db")}
    out["signal_abs_diff"] = {f: summ(v) for f, v in sg.items()}
    out["signal_fade_cancel_agreement"] = float(np.mean(
        [(rd(g(a, w, "signal.json"))["last1_rel_db"] > -10) == (float(pack[f"{a}/{w.name}::sig_last1_rel_db"]) > -10)
         for a, w, _ in items]))
    # 5a sidecar CLAP reproduction (arm A3)
    from transformers import AutoTokenizer, ClapFeatureExtractor, ClapModel
    mid, rev = "laion/clap-htsat-unfused", "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
    cm = ClapModel.from_pretrained(mid, revision=rev).eval()
    fe = ClapFeatureExtractor.from_pretrained(mid, revision=rev)
    tok = AutoTokenizer.from_pretrained(mid, revision=rev)
    win = int(fe.nb_max_samples)
    dc, dw = [], []
    a3 = [(a, w, sc) for a, w, sc in items if a == "A3"]
    with torch.no_grad():
        for a, w, sc in a3:
            mono = C.load(w).mean(0)
            center = (len(mono) - win) // 2
            chunks = [mono[i:i + win] for i in range(0, len(mono) - win + 1, win)]
            f = fe([c.astype(np.float32) for c in [mono[center:center + win], *chunks]], sampling_rate=48000,
                   return_tensors="pt")
            kw = {"input_features": f["input_features"]}
            if "is_longer" in f:
                kw["is_longer"] = f["is_longer"]
            e = torch.nn.functional.normalize(cm.get_audio_features(**kw).float(), dim=-1)
            enc = tok([C.caption(sc["example_id"])], padding=True, truncation=True, max_length=77, return_tensors="pt")
            t = torch.nn.functional.normalize(cm.get_text_features(**enc).float(), dim=-1)[0]
            s = (e @ t).numpy()
            dc.append(abs(float(s[0]) - sc["CLAP_center10s"]))
            dw.append(abs(float(s[1:].mean()) - sc["CLAP_windows"]))
    out["sidecar_clap_reproduction_A3"] = {
        "model": f"{mid}@{rev[:8]} (transformers), from the 16-bit WAV (sidecar used the float waveform before writing)",
        "CLAP_center10s_abs_diff": summ(dc), "CLAP_windows_abs_diff": summ(dw)}
    # 5b music model vs sidecar (all clips)
    xm = np.array([rd(g(a, w, "clap.json"))["CLAP_center10s_music"] for a, w, _ in items])
    xs = np.array([sc["CLAP_center10s"] for _, _, sc in items])
    xa3m = np.array([rd(g(a, w, "clap.json"))["CLAP_center10s_music"] for a, w, _ in a3])
    xa3s = np.array([sc["CLAP_center10s"] for _, _, sc in a3])
    out["clap_music_vs_sidecar"] = {
        "note": "different definitions: sidecar = laion/clap-htsat-unfused (general audio, HTSAT-tiny, transformers); "
                "ours = laion_clap music_audioset_epoch_15_esc_90.14 (HTSAT-base); same [10, 20) s window",
        "A3_mean_music": float(xa3m.mean()), "A3_mean_sidecar": float(xa3s.mean()),
        "A3_pearson_r": float(np.corrcoef(xa3m, xa3s)[0, 1]),
        "all_clips_mean_diff_music_minus_sidecar": float((xm - xs).mean()),
        "all_clips_pearson_r": float(np.corrcoef(xm, xs)[0, 1]), "n": int(len(xm))}
    # 5c retrieval sanity on arm A3
    ids = [sc["example_id"] for _, _, sc in a3]
    A_muq = np.stack([np.load(g(a, w, "muq_full.npy")) for a, w, _ in a3]).astype(np.float64)
    T_muq = np.stack([lt[i] for i in ids]).astype(np.float64)
    out["retrieval_sanity_A3"] = {"MuQ": retrieval(A_muq, T_muq)}
    cl = E.Clap()
    with torch.no_grad():
        T_cl = np.stack([cl.m.get_text_embedding([C.caption(i)], use_tensor=True).float()[0].numpy() for i in ids])
    A_cl = np.stack([np.load(g(a, w, "clap_fadtk.npy"))[10] for a, w, _ in a3]).astype(np.float64)
    out["retrieval_sanity_A3"]["CLAP_music_center"] = retrieval(A_cl, T_cl)
    # 6 caption file
    h = hashlib.sha256(C.CAPTIONS.read_bytes()).hexdigest()
    out["caption_file_sha256_prefix_match_laptop"] = h.startswith(sys.argv[1]) if len(sys.argv) > 1 else None
    C.write_json(C.RES / "verification.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
