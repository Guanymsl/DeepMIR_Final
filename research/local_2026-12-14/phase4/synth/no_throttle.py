"""Opt processes out of Windows 11 power throttling (EcoQoS 'efficiency mode'), which pins hidden background
processes to efficiency cores at low clock. Only touches the given PIDs (default: this process).
usage: python synth/no_throttle.py PID [PID ...]   |   from no_throttle import disable_throttling; disable_throttling()"""
import ctypes, os, sys
from ctypes import wintypes
class PPTS(ctypes.Structure):
    _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
def disable_throttling(pid=None):
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    h = k.GetCurrentProcess() if pid is None else k.OpenProcess(0x0200 | 0x0400, False, int(pid))  # SET_INFORMATION | QUERY
    if not h: return False
    st = PPTS(1, 0x1 | 0x4, 0)                    # EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION, state 0 = never throttle
    ok = bool(k.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st)))   # ProcessPowerThrottling = 4
    if pid is not None:
        k.SetPriorityClass(h, 0x20)               # NORMAL_PRIORITY_CLASS
        k.CloseHandle(h)
    return ok
if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(p, disable_throttling(p))
