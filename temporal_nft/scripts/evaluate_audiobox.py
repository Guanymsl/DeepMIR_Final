"""Reuse DeepMIR's Audiobox scoring code in its existing virtual environment."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT, GCCA, json_write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",type=int,required=True)
    args=parser.parse_args()
    deepmir=Path(os.environ.get("DEEPMIR_ROOT",GCCA.parent/"deepmir"))
    sys.path.insert(0,str(deepmir/"rm"))
    from audiobox_features import AXES, AudioboxEmbedder
    import soundfile as sf
    import torch
    # CPU fallback lets scoring run beside long GPU jobs; scores do not depend on the device.
    scorer=AudioboxEmbedder(device="cuda" if torch.cuda.is_available() else "cpu",batch_windows=12)
    folder=ROOT/"results/holdout"/f"lane{args.lane}_30s"
    manifest=json.loads((folder/"complete.json").read_text())
    for model in manifest["models"]:
        files=sorted((folder/model).glob("*.wav"))
        if len(files)!=manifest["prompts"]:
            raise RuntimeError(f"{model}: missing test audio")
        pending=[path for path in files if not path.with_suffix(".aes.json").exists()]
        for start in range(0,len(pending),4):
            selected=pending[start:start+4]
            inputs=[sf.read(path,dtype="float32",always_2d=True) for path in selected]
            scores,_,_=scorer.embed([x.mean(1) for x,_ in inputs],[sr for _,sr in inputs])
            for path,score in zip(selected,scores.tolist()):
                json_write(path.with_suffix(".aes.json"),dict(zip(AXES,score)))
        print(f"{model}: {len(files)} Audiobox scores",flush=True)
    json_write(folder/"audiobox_complete.json",{"n_models":len(manifest["models"]),"n_prompts":manifest["prompts"]})


if __name__=="__main__":
    main()
