"""Minimal pytest-compatible runner (pytest is not installed in the local torch environment).

usage: python minitest.py test_a.py [test_b.py ...]
Supports what the study10s tests use: test_* functions, pytest.raises, @pytest.fixture (function/module scope),
the built-in fixtures tmp_path and tmp_path_factory. With real pytest installed the same files run under pytest.
"""
import contextlib
import importlib.util
import inspect
import shutil
import sys
import tempfile
import traceback
import types
from pathlib import Path


def _install_shim():
    try:
        import pytest  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("pytest")

    @contextlib.contextmanager
    def raises(exc, match=None):
        class Info:
            value = None
        info = Info()
        try:
            yield info
        except exc as e:  # noqa: PERF203
            info.value = e
            if match is not None:
                import re
                if not re.search(match, str(e)):
                    raise AssertionError(f"{e!r} does not match {match!r}")
            return
        raise AssertionError(f"DID NOT RAISE {exc}")

    def fixture(fn=None, scope="function"):
        def wrap(f):
            f._mini_fixture = scope
            return f
        return wrap(fn) if fn is not None else wrap

    mod.raises, mod.fixture = raises, fixture
    sys.modules["pytest"] = mod


class _Factory:
    def __init__(self, root):
        self.root, self.n = Path(root), 0

    def mktemp(self, name):
        self.n += 1
        p = self.root / f"{name}{self.n}"
        p.mkdir()
        return p


def run_file(path):
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    root = Path(tempfile.mkdtemp(prefix="minitest_"))
    factory = _Factory(root)
    fixtures = {n: f for n, f in vars(mod).items() if callable(f) and hasattr(f, "_mini_fixture")}
    module_cache = {}

    def resolve(name):
        if name == "tmp_path":
            return factory.mktemp("tmp")
        if name == "tmp_path_factory":
            return factory
        f = fixtures[name]
        if f._mini_fixture == "module" and name in module_cache:
            return module_cache[name]
        val = f(**{p: resolve(p) for p in inspect.signature(f).parameters})
        if f._mini_fixture == "module":
            module_cache[name] = val
        return val

    ok = fail = 0
    for name, fn in list(vars(mod).items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn(**{p: resolve(p) for p in inspect.signature(fn).parameters})
            ok += 1
            print(f"PASS {path.name}::{name}")
        except Exception:  # noqa: BLE001
            fail += 1
            print(f"FAIL {path.name}::{name}\n{traceback.format_exc()}")
    shutil.rmtree(root, ignore_errors=True)
    return ok, fail


if __name__ == "__main__":
    _install_shim()
    tot_ok = tot_fail = 0
    for f in sys.argv[1:]:
        o, x = run_file(f)
        tot_ok, tot_fail = tot_ok + o, tot_fail + x
    print(f"== {tot_ok} passed, {tot_fail} failed")
    sys.exit(1 if tot_fail else 0)
