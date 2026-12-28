"""Robust_RM M3 scoring server for training processes that cannot import the official scorer in-process.

The training env (torch 2.10 / transformers 4.57 / numpy 2.3, no laion_clap) and the M3 env (torch 2.8 /
transformers 4.51 / numpy 1.26 / laion_clap 1.1.7) differ, so the RL trainer talks to this process instead.
It runs reward_adapter.TeamRM (adapter revision 2) unchanged, in the M3 venv, on the GPU the job was given
(CUDA_VISIBLE_DEVICES is inherited). It is started ONLY by reward_adapter.TeamRMSubprocess, never by hand.

Protocol (binary, over the inherited stdin/stdout pipes; anything the libraries print goes to stderr):
  frame  = 8-byte little-endian header length | UTF-8 JSON header | payload of header["payload_bytes"] bytes
  ready  server -> client, once:  {"type": "ready", "protocol", "info": TeamRM.info() + stable server fields,
                                   "runtime": {pid, GPU, CUDA_VISIBLE_DEVICES, ...}}
         (or {"type": "error", ...} and exit 2 if the RM cannot be built)
  score  client -> server: {"op": "score", "id", "shape": [B, C, T], "sample_rate", "prompts", "strict"}
         payload = float32 little-endian, C order.  Reply {"ok": true, "id", "n", "reports"} + float64 LE scores,
         or {"ok": false, "id", "error", "traceback"}: the client raises (a scoring error never yields a number).
  info / ping / shutdown  header only.
Lifetime: exits on stdin EOF (client gone or closed), on "shutdown", and on SIGTERM. At start it sets
PR_SET_PDEATHSIG = SIGTERM and refuses to run if its parent is not --parent-pid; a watchdog thread also exits
if the parent changes. Inside a Slurm job every process is killed with the job anyway."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

PROTOCOL = 1
HERE = Path(__file__).resolve().parent


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def send(f, hdr: dict, payload: bytes = b"") -> None:
    h = json.dumps(dict(hdr, payload_bytes=len(payload)), default=_json_default).encode("utf-8")
    f.write(struct.pack("<Q", len(h)))
    f.write(h)
    if payload:
        f.write(payload)
    f.flush()


def _read_exact(f, n: int):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            if buf:
                raise EOFError(f"truncated frame ({len(buf)}/{n} bytes)")
            return None
        buf += chunk
    return bytes(buf)


def recv(f):
    raw = _read_exact(f, 8)
    if raw is None:
        return None, None
    h = _read_exact(f, struct.unpack("<Q", raw)[0])
    if h is None:
        raise EOFError("truncated header")
    hdr = json.loads(h.decode("utf-8"))
    n = int(hdr.get("payload_bytes", 0))
    payload = _read_exact(f, n) if n else b""
    if n and payload is None:
        raise EOFError("truncated payload")
    return hdr, payload


def _pdeathsig(parent_pid: int) -> None:
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, int(signal.SIGTERM))   # PR_SET_PDEATHSIG
    except OSError:  # pragma: no cover - non-Linux
        pass
    if parent_pid and os.getppid() != parent_pid:
        sys.exit(3)                                                               # parent already gone

    def watchdog():
        while True:
            time.sleep(5)
            if os.getppid() != parent_pid:
                os._exit(4)
    if parent_pid:
        threading.Thread(target=watchdog, daemon=True).start()


def sha256_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    # The protocol owns the original stdout; library prints (laion_clap "Load Checkpoint...") go to stderr.
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_in = os.fdopen(os.dup(0), "rb")
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--microbatch", type=int, default=1)
    ap.add_argument("--crop-pad", default="official_first_30s")
    ap.add_argument("--parent-pid", type=int, default=0)
    a = ap.parse_args(argv)
    _pdeathsig(a.parent_pid)
    sys.path.insert(0, str(HERE))
    try:
        import numpy as np
        import reward_adapter as ra
        rm = ra.TeamRM(device=a.device, repo=a.repo, microbatch=a.microbatch, crop_pad=a.crop_pad)
        info = rm.info()
    except BaseException as e:  # noqa: BLE001 - report every start-up failure to the client, then exit non-zero
        send(proto_out, {"type": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 2
    import torch
    dev = {}
    if rm.device == "cuda":
        p = torch.cuda.get_device_properties(torch.cuda.current_device())
        dev = {"name": p.name, "uuid": str(getattr(p, "uuid", "")), "total_mb": p.total_memory / 2**20}
    # info() must be stable across jobs / nodes / resumes (train10 compares it on --resume): no pid, GPU id here.
    info["server"] = {"protocol": PROTOCOL, "python": sys.executable, "server_sha256": sha256_file(__file__),
                      "reward_adapter_sha256": sha256_file(ra.__file__), "numpy": np.__version__,
                      "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                      "cudnn": torch.backends.cudnn.version()}
    runtime = {"pid": os.getpid(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpu": dev,
               "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
               "ld_library_path": os.environ.get("LD_LIBRARY_PATH"),
               "env_sha256": hashlib.sha256(json.dumps(sorted(os.environ.items())).encode()).hexdigest()}
    send(proto_out, {"type": "ready", "protocol": PROTOCOL, "info": info, "runtime": runtime})
    while True:
        hdr, payload = recv(proto_in)
        if hdr is None:
            return 0                                                   # client closed the pipe / died
        op, rid = hdr.get("op"), hdr.get("id")
        if op == "score":
            try:
                B, C, T = (int(v) for v in hdr["shape"])
                if len(payload) != B * C * T * 4:
                    raise ValueError(f"payload has {len(payload)} bytes, shape {B, C, T} needs {B * C * T * 4}")
                x = np.frombuffer(payload, dtype="<f4").reshape(B, C, T).astype(np.float32, copy=True)
                s = rm.score(x, int(hdr["sample_rate"]), hdr.get("prompts"), strict=bool(hdr.get("strict", True)))
                send(proto_out, {"ok": True, "id": rid, "n": int(len(s)), "reports": rm.last_reports},
                     np.ascontiguousarray(s, dtype="<f8").tobytes())
            except Exception as e:  # noqa: BLE001 - returned to the client, which raises
                send(proto_out, {"ok": False, "id": rid, "error": f"{type(e).__name__}: {e}",
                                 "traceback": traceback.format_exc()})
        elif op == "info":
            send(proto_out, {"ok": True, "id": rid, "info": info, "profile": rm.profile})
        elif op == "ping":
            send(proto_out, {"ok": True, "id": rid})
        elif op == "shutdown":
            send(proto_out, {"ok": True, "id": rid, "profile": rm.profile})
            return 0
        else:
            send(proto_out, {"ok": False, "id": rid, "error": f"unknown op {op!r}"})


if __name__ == "__main__":
    sys.exit(main())
