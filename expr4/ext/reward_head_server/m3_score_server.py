"""Scoring server of a train_variant run with the `reward_head` override (ext/reward_head.py; wave 33b, E2b).

It runs the UNCHANGED research/study10s/rm/m3_score_server.py with the UNCHANGED reward_adapter.TeamRM (commit, M3
checkpoint, encoders, preprocessing, microbatch 1: every official check still runs) and replaces one object: the MLP head
on the 2048 features, by another head checkpoint of the same Robust_RM checkout, loaded with the official
robust_rm.models.tunejury.load_head. The file name is fixed by the client (reward_adapter.TeamRMSubprocess starts
HERE / "m3_score_server.py"); ext/reward_head.py points a private copy of that client at this folder.

$EXPR4_REWARD_HEAD (JSON, set by ext/reward_head.py): adapter_dir, name, checkpoint (relative to the checkout), sha256,
version. A wrong sha256 or a head of another shape is a start-up error: the client raises, no clip is scored."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

ENV = "EXPR4_REWARD_HEAD"


def head_class(ra, head: dict):
    """reward_adapter.TeamRM whose head is head["checkpoint"] (sha256-pinned) instead of the M3 head."""

    class HeadRM(ra.TeamRM):
        name = f"robust_rm_{head['name']}_head"
        version = head["version"]

        def __init__(self, **kw):
            super().__init__(**kw)                    # the official scorer with M3: sha256, commit, encoders checked
            ck = Path(self.repo) / head["checkpoint"]
            sha = ra.weights_sha256(ck)
            if sha != head["sha256"]:
                raise ValueError(f"reward head {head['name']}: checkpoint sha256 {sha} != {head['sha256']}")
            from robust_rm.models.tunejury import load_head
            model = load_head(self.device, ck)

            def shapes(m):
                return {k: tuple(v.shape) for k, v in m.state_dict().items()}
            if type(model) is not type(self.model) or shapes(model) != shapes(self.model):
                raise ValueError(f"reward head {head['name']} does not have the architecture of the M3 head")
            self.encoder_side_weights_sha256 = self.weights_sha256()
            self.model, self.weights_path, self._sha = model, str(ck), sha

        def info(self):
            return dict(super().info(), reward_head={
                "name": head["name"], "checkpoint": head["checkpoint"], "sha256": self._sha,
                "replaced_head_sha256": self.encoder_side_weights_sha256,
                "server_wrapper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})

    return HeadRM


def main(argv=None) -> int:
    head = json.loads(os.environ[ENV])
    rm_dir = Path(head["adapter_dir"])
    sys.path.insert(0, str(rm_dir))
    import reward_adapter as ra                       # the module the official server imports (same sys.modules entry)
    ra.TeamRM = head_class(ra, head)
    spec = importlib.util.spec_from_file_location("m3_score_server_official", rm_dir / "m3_score_server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    return server.main(argv)


if __name__ == "__main__":
    sys.exit(main())
