"""Run the frozen block_score_gram.py on a prompt-group subset of a D1 file without changing it: d1_analysis.load is
wrapped so that it returns subset(load(path), range(a, n_groups)), then block_score_gram.py runs unchanged via runpy.
usage: python bsg_subset.py OUT.json FILE.pt FIRST_GROUP      (e.g. 6 = the D1-ext confirmation set)"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import d1_analysis as d1

out, path, first = sys.argv[1], sys.argv[2], int(sys.argv[3])
_load = d1.load


def load_subset(p):
    d = _load(p)
    return d1.subset(d, range(first, len(d["groups"])))


d1.load = load_subset
sys.argv = ["block_score_gram.py", out, path]
runpy.run_path(str(Path(__file__).resolve().parent / "block_score_gram.py"), run_name="__main__")
