"""Detachment test: writes a heartbeat every 5 s for N seconds, with session id, parent pid and CUDA status."""
import ctypes, json, os, sys, time
from pathlib import Path
out = Path(sys.argv[1]); n = int(sys.argv[2])
sid = ctypes.c_ulong(); ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
try:
    import torch; cuda = torch.cuda.is_available() and torch.cuda.device_count() > 0
    if cuda: x = torch.ones(1, device="cuda").sum().item()
except Exception as e: cuda = f"err {e}"
for i in range(n // 5):
    out.write_text(json.dumps({"t": time.strftime("%H:%M:%S"), "i": i, "pid": os.getpid(), "ppid": os.getppid(), "session": sid.value, "cuda": cuda}))
    time.sleep(5)
out.write_text(out.read_text()[:-1] + ', "finished": true}')
