"""Score a gen10.py output folder (<out>/<arm>/<example_id>_k<k>.wav) with a reward adapter.

usage: python score_dir.py --dir <out>/<arm> --rm team --out <scores.json> [--device cuda]
Writes {"adapter": info(), "rows": [{example_id, k, score}], "sha256_of_wavs": ...}. Used for lr screening on
dev_screen (team RM) and for Best-of-N selection; the old RM column inside gen10's JSON stays a reference only.
Prompts are read from gen10's per-clip JSON only when the adapter is prompt-conditioned (caption via splits10).
--expect-split checks that the folder holds exactly one split's prompts (sha256 of the sorted, newline-joined ids),
so a screening folder built from a stale split (e.g. dev_screen_instr v1 with 80 prompts) is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SPLIT_SET_SHA256 = {   # sha256("\n".join(sorted(example_ids))) under instrumental_filter_v2
    "dev_screen_instr_v2": "6a6e9c021c457a5f665b9b54336c809108f1290da1aadeb8abe6ee7d935e58bd",   # 78 prompts
    "dev_panel_instr": "9e560d8a908267865bcc88c21905ca00dd258c5c8f2bd2f3e900078f59799095",       # 20 prompts
}

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rm"))
import reward_adapter as ra  # noqa: E402


def main(argv=None, adapter=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rm", default="team")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--captions", help="JSON {example_id: caption} (needed for a prompt-conditioned RM)")
    ap.add_argument("--rm-freeze", help="FREEZE.json (required for a MAIN RM)")
    ap.add_argument("--reference-ok", action="store_true", help="allow a non-MAIN RM (reference / smoke columns only)")
    ap.add_argument("--expect-split", choices=sorted(SPLIT_SET_SHA256), help="refuse unless the folder's prompt set matches")
    a = ap.parse_args(argv)
    import soundfile as sf
    adapter = adapter or ra.build_adapter(a.rm, **({"device": a.device} if a.rm == "old_aime_reference" else {}))
    if adapter.label == "MAIN":
        import rm_validation
        if not a.rm_freeze or rm_validation.verify_freeze(adapter, a.rm_freeze):
            raise SystemExit("MAIN RM must match its FREEZE.json (--rm-freeze)")
    elif not a.reference_ok:
        raise SystemExit(f"{adapter.name} is {adapter.label}; pass --reference-ok for a reference/smoke column")
    if a.expect_split:
        ids = sorted({w.stem.rsplit("_k", 1)[0] for w in Path(a.dir).glob("*_k*.wav") if not w.name.endswith(".tmp.wav")})
        if hashlib.sha256("\n".join(ids).encode()).hexdigest() != SPLIT_SET_SHA256[a.expect_split]:
            raise SystemExit(f"prompt set in {a.dir} ({len(ids)} ids) is not {a.expect_split}")
    caps = json.loads(Path(a.captions).read_text(encoding="utf-8")) if a.captions else None
    rows, h = [], hashlib.sha256()
    for wav in sorted(Path(a.dir).glob("*_k*.wav")):
        if wav.name.endswith(".tmp.wav"):
            continue
        ident, k = wav.stem.rsplit("_k", 1)
        x, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        h.update(wav.read_bytes())
        prompts = [caps[ident]] if adapter.prompt_conditioned else None
        rows.append({"example_id": ident, "k": int(k), "score": float(adapter.score(x.T[None], sr, prompts)[0])})
    res = {"adapter": adapter.info(), "dir": str(Path(a.dir).resolve()), "n": len(rows),
           "sha256_of_wavs": h.hexdigest(), "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    main()
