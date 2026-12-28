import sys, itertools, math; from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, bon10 as b

def test_weights_sum_to_one():
    for N in (1, 4, 8, 16): assert abs(b.bon_weights(16, N).sum() - 1) < 1e-12

def test_exact_vs_enumeration():
    rng = np.random.default_rng(1); V = rng.normal(size=(3, 8)); S = rng.normal(size=(3, 8))
    for N in (1, 3, 8):
        brute = np.array([np.mean([V[p, max(c, key=lambda j: S[p, j])] for c in itertools.combinations(range(8), N)]) for p in range(3)])
        assert np.allclose(b.expected_bon(V, S, N), brute)

def test_N1_is_mean_and_NM_is_argmax():
    rng = np.random.default_rng(2); V = rng.normal(size=(5, 16)); S = rng.normal(size=(5, 16))
    assert np.allclose(b.expected_bon(V, S, 1), V.mean(1))
    assert np.allclose(b.expected_bon(V, S, 16), V[np.arange(5), S.argmax(1)])

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("PASS", n)
