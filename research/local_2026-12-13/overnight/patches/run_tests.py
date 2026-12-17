"""Run test_*.py without pytest installed (minimal shim: approx, mark.skipif). Real pytest also works."""
import importlib, math, sys, traceback, types
from pathlib import Path

if "pytest" not in sys.modules:
    try:
        import pytest  # noqa: F401
    except ImportError:
        shim = types.ModuleType("pytest")
        class _Approx:
            def __init__(self, v, rel=1e-6, abs=1e-12): self.v, self.rel, self.abs = v, rel, abs
            def __eq__(self, o): return math.isclose(o, self.v, rel_tol=self.rel, abs_tol=self.abs)
        shim.approx = _Approx
        class _Mark:
            @staticmethod
            def skipif(cond, reason=""):
                def deco(f):
                    f._skip = (cond, reason); return f
                return deco
        shim.mark = _Mark()
        sys.modules["pytest"] = shim
sys.path.insert(0, str(Path(__file__).parent))
fails = 0
for path in sorted(Path(__file__).parent.glob("test_*.py")):
    mod = importlib.import_module(path.stem)
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        f = getattr(mod, name)
        cond, reason = getattr(f, "_skip", (False, ""))
        if cond:
            print(f"SKIP {path.stem}::{name} ({reason})"); continue
        try:
            f(); print(f"PASS {path.stem}::{name}")
        except Exception:
            fails += 1; print(f"FAIL {path.stem}::{name}"); traceback.print_exc()
print("FAILED" if fails else "ALL PASSED", fails)
sys.exit(1 if fails else 0)
