"""Study 7 library: keyword taxonomy (transparent), sampling-distribution maths, diversity metrics.

Pure numpy; no private data is read here (the data scripts pass captions in and only aggregates come out).
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Sequence

import numpy as np

# --------------------------------------------------------------------------------------------- taxonomy
# Transparent keyword taxonomy (v1). Matching: lower-cased caption, whole-word regex. A caption can hit several
# categories. Written before looking at any per-category count; only aggregate counts are ever published.
TAXONOMY: Dict[str, Dict[str, List[str]]] = {
    "genre": {
        "rock": ["rock", "rock and roll", "rock n roll", "indie rock", "hard rock", "soft rock"],
        "pop": ["pop", "k-pop", "kpop", "j-pop", "synthpop", "synth-pop"],
        "jazz": ["jazz", "swing", "bebop", "big band", "fusion"],
        "blues": ["blues", "bluesy"],
        "classical": ["classical", "baroque", "symphonic", "romantic era", "chamber music", "opera"],
        "electronic_dance": ["electronic", "edm", "techno", "house", "trance", "dubstep", "electro", "synthwave",
                             "drum and bass", "drum n bass", "dnb", "dance", "club", "breakbeat", "idm", "chiptune"],
        "hiphop": ["hip hop", "hip-hop", "hiphop", "rap", "trap", "boom bap", "grime", "drill"],
        "rnb_soul_funk": ["r&b", "rnb", "soul", "funk", "funky", "disco", "motown", "neo soul"],
        "country_folk": ["country", "folk", "bluegrass", "americana", "singer-songwriter"],
        "metal_punk": ["metal", "heavy metal", "punk", "hardcore", "grunge", "metalcore", "thrash"],
        "reggae_ska": ["reggae", "ska", "dub", "dancehall"],
        "latin": ["latin", "salsa", "bossa nova", "bossa", "samba", "tango", "reggaeton", "flamenco", "cumbia",
                  "mariachi", "bachata", "merengue"],
        "ambient_chill": ["ambient", "new age", "meditation", "meditative", "drone", "chillout", "chill",
                          "lounge", "lo-fi", "lofi", "downtempo"],
        "world_traditional": ["traditional", "ethnic", "indian", "arabic", "african", "celtic", "irish", "chinese",
                              "japanese", "middle eastern", "bollywood", "carnatic", "hindustani", "turkish",
                              "persian", "greek", "balkan", "klezmer", "polka", "gamelan"],
        "cinematic_game": ["cinematic", "soundtrack", "film score", "movie", "epic", "trailer", "video game",
                           "game music", "orchestral score"],
        "gospel_religious": ["gospel", "hymn", "church", "devotional", "worship", "spiritual"],
        "marching_military": ["marching band", "march", "military"],
    },
    "instrument": {
        "piano_keys": ["piano", "keyboard", "keyboards", "keys", "organ", "harpsichord", "rhodes", "electric piano"],
        "guitar": ["guitar", "guitars", "acoustic guitar", "electric guitar", "guitarist"],
        "bass": ["bass", "bassline", "bass line", "bass guitar", "upright bass", "double bass", "sub bass"],
        "drums_percussion": ["drum", "drums", "percussion", "percussive", "snare", "kick", "hi-hat", "hihat",
                             "cymbal", "cymbals", "tabla", "conga", "congas", "bongo", "bongos", "timpani",
                             "drum machine", "drumming"],
        "strings": ["violin", "violins", "viola", "cello", "cellos", "string", "strings", "fiddle"],
        "synth": ["synth", "synths", "synthesizer", "synthesizers", "synthesiser", "pad", "pads", "arpeggiator"],
        "brass": ["trumpet", "trumpets", "trombone", "horn", "horns", "brass", "tuba", "french horn"],
        "woodwind_reed": ["flute", "flutes", "saxophone", "sax", "clarinet", "oboe", "bassoon", "recorder",
                          "harmonica", "accordion", "bagpipe", "bagpipes"],
        "plucked_world": ["ukulele", "banjo", "mandolin", "sitar", "harp", "lute", "oud", "koto", "guzheng",
                          "erhu", "balalaika", "bouzouki", "zither", "kalimba"],
        "mallet_bells": ["xylophone", "marimba", "vibraphone", "glockenspiel", "bells", "chimes", "steel drum",
                         "steel drums", "celesta"],
        "orchestra_ensemble": ["orchestra", "orchestral", "symphony", "ensemble", "string quartet", "band"],
        "turntable_samples": ["808", "sampler", "turntable", "turntables", "scratching", "vinyl", "sample"],
    },
    "mood": {
        "happy_energetic": ["happy", "upbeat", "cheerful", "joyful", "energetic", "uplifting", "playful", "fun",
                            "groovy", "lively", "bright"],
        "sad_emotional": ["sad", "melancholic", "melancholy", "somber", "sombre", "emotional", "sorrowful",
                          "nostalgic", "longing"],
        "calm_relaxing": ["calm", "relaxing", "soothing", "peaceful", "mellow", "gentle", "soft", "tranquil",
                          "serene", "dreamy"],
        "dark_tense": ["dark", "ominous", "suspense", "suspenseful", "tense", "eerie", "scary", "creepy",
                       "mysterious", "haunting"],
        "intense_aggressive": ["intense", "aggressive", "powerful", "heavy", "loud", "energetic and aggressive"],
        "romantic": ["romantic", "sentimental", "love", "passionate", "sensual"],
    },
    "tempo": {
        "fast": ["fast", "fast tempo", "uptempo", "up-tempo", "quick", "rapid"],
        "slow": ["slow", "slow tempo", "downtempo", "slowly"],
        "medium": ["medium tempo", "moderate tempo", "mid-tempo", "midtempo", "medium-paced"],
        "bpm_number": ["bpm"],
    },
    "recording_quality": {
        "low_quality_described": ["low quality", "poor quality", "poor audio quality", "low audio quality",
                                  "bad quality", "noisy", "amateur", "amateur recording", "muffled",
                                  "low-quality", "lo-fi recording", "distorted recording", "mono"],
        "high_quality_described": ["high quality", "high-quality", "good quality", "professional", "studio quality",
                                   "well recorded", "crisp", "clean"],
        "live_recording": ["live performance", "live recording", "live", "concert", "audience", "crowd"],
    },
    "voice_words": {
        "voice_word_present": ["vocal", "vocals", "voice", "voices", "singer", "singing", "sings", "sung", "choir",
                               "humming", "hums", "rapping", "rapper", "chant", "chanting", "vocalist"],
    },
}

_PATTERNS = {fam: {cat: re.compile(r"(?<![a-z0-9])(" + "|".join(sorted((re.escape(k) for k in kws), key=len,
                                                                       reverse=True)) + r")(?![a-z0-9])")
                   for cat, kws in cats.items()} for fam, cats in TAXONOMY.items()}
_BASS_DRUM = re.compile(r"(?<![a-z0-9])bass drum")


def taxonomy_hits(caption: str) -> Dict[str, Dict[str, bool]]:
    """Per family / category: does the caption contain any keyword (whole-word)? 'bass drum' does not count as bass."""
    c = caption.lower()
    out = {}
    for fam, cats in _PATTERNS.items():
        out[fam] = {}
        for cat, pat in cats.items():
            if cat == "bass":
                c2 = _BASS_DRUM.sub(" ", c)
                out[fam][cat] = bool(pat.search(c2))
            else:
                out[fam][cat] = bool(pat.search(c))
    return out


def taxonomy_counts(captions: Sequence[str]) -> Dict:
    """Aggregate counts only (no per-caption output)."""
    n = len(captions)
    agg = {fam: {cat: 0 for cat in cats} for fam, cats in TAXONOMY.items()}
    any_hit = {fam: 0 for fam in TAXONOMY}
    n_cats = {fam: [] for fam in TAXONOMY}
    for cap in captions:
        h = taxonomy_hits(cap)
        for fam, cats in h.items():
            k = sum(cats.values())
            n_cats[fam].append(k)
            any_hit[fam] += int(k > 0)
            for cat, v in cats.items():
                agg[fam][cat] += int(v)
    out = {"n": n, "counts": agg, "frac_with_any": {f: (any_hit[f] / n if n else float("nan")) for f in agg},
           "mean_categories_per_caption": {f: (float(np.mean(v)) if v else float("nan")) for f, v in n_cats.items()}}
    for fam in ("genre", "instrument"):
        c = np.array(list(agg[fam].values()), float)
        out.setdefault("coverage", {})[fam] = coverage_stats(c)
    return out


def coverage_stats(counts: np.ndarray) -> Dict:
    """Entropy-based effective number, Gini, max share of a count vector (categories with zero count included)."""
    c = np.asarray(counts, float)
    tot = c.sum()
    if tot <= 0:
        return {"effective_number": 0.0, "gini": float("nan"), "max_share": float("nan"), "k": int(len(c))}
    p = c / tot
    nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum())
    return {"effective_number": float(math.exp(H)), "gini": gini(c), "max_share": float(p.max()), "k": int(len(c)),
            "n_zero": int((c == 0).sum())}


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    i = np.arange(1, n + 1)
    return float((2 * (i * x).sum() / (n * x.sum())) - (n + 1) / n)


# --------------------------------------------------------------------------------------- sampling maths
def iw_weights(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Importance weights q_i/p_i (target q, sampler p). Raises if p_i = 0 where q_i > 0 (unbiasedness fails)."""
    q, p = np.asarray(q, float), np.asarray(p, float)
    if np.any((p <= 0) & (q > 0)):
        raise ValueError("sampler has zero mass where target has mass: IW estimator cannot be unbiased")
    w = np.zeros_like(q)
    m = p > 0
    w[m] = q[m] / p[m]
    return w


def iw_second_moment(q: np.ndarray, p: np.ndarray, m2: np.ndarray) -> float:
    """E_p ||(q_i/p_i) g_i||^2 = sum_i q_i^2 m2_i / p_i, with m2_i = E||g_i||^2."""
    q, p, m2 = map(lambda a: np.asarray(a, float), (q, p, m2))
    m = q > 0
    return float((q[m] ** 2 * m2[m] / p[m]).sum())


def optimal_sampler(q: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """Variance-optimal IS distribution p_i ∝ q_i sqrt(m2_i) (minimises sum q_i^2 m2_i / p_i)."""
    s = np.asarray(q, float) * np.sqrt(np.asarray(m2, float))
    return s / s.sum()


def chi2_plus_one(q: np.ndarray, p: np.ndarray) -> float:
    """sum q_i^2/p_i = 1 + chi^2(q||p) = E_p[w^2]; per-sample ESS fraction = 1 / this."""
    return iw_second_moment(q, p, np.ones_like(np.asarray(q, float)))


def kl(p: np.ndarray, q: np.ndarray) -> float:
    p, q = np.asarray(p, float), np.asarray(q, float)
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum())


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def eff_num(p: np.ndarray) -> float:
    p = np.asarray(p, float)
    p = p[p > 0] / p.sum()
    return float(math.exp(-(p * np.log(p)).sum()))


def softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(x, float) / temp
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def mix_uniform(p: np.ndarray, eps: float) -> np.ndarray:
    """(1-eps) p + eps uniform: guarantees p_i >= eps/N, bounds IW weights by N/eps."""
    p = np.asarray(p, float)
    return (1 - eps) * p / p.sum() + eps / len(p)


def stratified_variance(cluster_means: np.ndarray, cluster_vars: np.ndarray, cluster_w: np.ndarray, n: int) -> Dict:
    """Variance of the mean estimator of sum_c w_c mu_c: simple random sampling (SRS) vs proportional stratified.
    SRS: (sum w_c (var_c + (mu_c - mu)^2)) / n; proportional stratified: sum w_c var_c / n (ignores rounding)."""
    w = np.asarray(cluster_w, float) / np.sum(cluster_w)
    mu = float((w * cluster_means).sum())
    within = float((w * cluster_vars).sum())
    between = float((w * (np.asarray(cluster_means) - mu) ** 2).sum())
    return {"srs": (within + between) / n, "stratified_prop": within / n, "between_share": between / (within + between)}


# ------------------------------------------------------------------------------- dynamics helpers (MC-3/4)
def adam_iw_quadratic(a, q, p, iw: bool, lr=0.01, T=20000, seed=0, noise=1.0, w_clip=None,
                      b1=0.9, b2=0.999, eps=1e-8):
    """Scalar parameter, per-prompt loss (theta - a_i)^2 / 2 (+ gradient noise). Prompt i ~ p each step; gradient
    multiplied by w_i = q_i/p_i when iw. Returns the mean of theta over the last 20 % of steps.
    Minimiser of J_q = sum q_i a_i; of J_p = sum p_i a_i."""
    rng = np.random.default_rng(seed)
    a, q, p = map(lambda x: np.asarray(x, float), (a, q, p))
    th, m, v = 0.0, 0.0, 0.0
    w = q / p
    if w_clip is not None:
        w = np.minimum(w, w_clip)
    idx = rng.choice(len(a), size=T, p=p / p.sum())
    xi = rng.normal(0, noise, T)
    keep = []
    for t in range(1, T + 1):
        i = idx[t - 1]
        g = (th - a[i] + xi[t - 1]) * (w[i] if iw else 1.0)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        th -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        if t > 0.8 * T:
            keep.append(th)
    return float(np.mean(keep))


def feedback_two_arm(sign: int, T=400, temp=0.2, eta=0.02, hack_gain=2.0, true_gain=1.0):
    """Deterministic mean-field: arm 0 is hackable (proxy rises hack_gain per unit training, true does not),
    arm 1 is honest (proxy = true rises true_gain per unit). Sampler p0 = softmax(sign * R / temp)[0].
    Returns the trajectory of p0 (sign = +1: easy/high-reward-first; -1: hard-first)."""
    R = np.zeros(2)
    out = []
    for _ in range(T):
        z = sign * R / temp
        z -= z.max()
        p = np.exp(z) / np.exp(z).sum()
        out.append(float(p[0]))
        R[0] += eta * hack_gain * p[0]
        R[1] += eta * true_gain * p[1]
    return np.array(out)
