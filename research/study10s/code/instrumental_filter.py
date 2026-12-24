"""instrumental_filter_v2: decide, from a MusicCaps caption alone, whether the prompt asks for human voice.

v2 (2026-12-15): adds narrates/narrated, recitation, preaching, sermon, commentary, interview, podcast (voice) and duet,
hymn, nursery rhyme / rhyme, counting aloud / count-in, crowd, vocables, mantra, mumbling, babbling, whoop (uncertain,
counted as voice), after the independent review found misses (M1).  v1 is kept as instrumental_filter_v1.py.
Rule (deterministic; the same code is used for every split, the frozen final test included once it is legally opened):
  * A caption REQUIRES VOICE if it contains at least one voice mention that is not negated.
    Voice mentions: singing / vocals / voice / choir / chant / rap / speech, talking, chatter, narration /
    humming (a person humming, not electrical hum) / lyrics / a cappella / yodel / beatbox / scat / falsetto /
    shouting, screaming, yelling, cheering, laughing, whispering, growling / vocal-like sounds (synth choir,
    talk box, vocoder, auto-tune, vocal chops, "ooh"/"aah").
  * A mention is NEGATED when, inside the same sentence, a negator ("no", "without", "not", "lack", "absence of",
    "devoid of", "free of", "instead of", "in place of", "none", "n't") occurs within the 5 preceding words (v1 fix:
    the phrases must be complete, so "all over the place" / "free time" do not negate), or the
    mention is followed by "absent / missing / not present", or the token itself is "non-vocal", "vocal-free",
    "vocalless", "voiceless", "no-vocal".
  * "instrumental" never negates a mention on its own ("playback instrumental" is MusicCaps wording for a backing track).
  * "the hum of <X>" and hum next to noise words is instrument / electrical hum, not voice (flagged, not counted).
  * UNCERTAIN mentions (humming by a person, "crowd" sounds, talk box, "lyrical", "voice-like") are counted as
    voice: when in doubt the prompt is excluded (conservative).  They are flagged so a reviewer can audit the rule.
Prompts that require voice are EXCLUDED, never rewritten.  Replacement prompts come from the same split in its
existing fixed order (see select_instrumental()).

usage: python instrumental_filter.py MANIFEST.json OUT.json      (MANIFEST rows: example_id, caption, ...)
The script refuses any path containing "frozen_candidate_list" unless --final-test-authorised is given; that flag
must only be used after the user has authorised opening the frozen set.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

VERSION = "instrumental_filter_v2"
FROZEN = "frozen_candidate_list"

# (pattern, kind) ; kind "voice" = clear voice request, "uncertain" = counted as voice but flagged
VOICE = [
    (r"vocal(s|ist|ists|isation|ization|ising|izing|ly)?", "voice"),
    (r"voices?", "voice"),
    (r"sing(s|ing|er|ers)?|sung|sang", "voice"),
    (r"choir(s)?|choral|chorale", "voice"),
    (r"chant(s|ing|ed)?", "voice"),
    (r"rap(s|ping|per|pers|ped)?", "voice"),
    (r"spoken|speech(es)?|speak(s|ing)?|talk(s|ing)?|chatter(ing)?|chatting|conversation(s)?|narrat(ion|or|ing)|"
     r"announc(er|ement|ing)|voice-?over|monologue|dialogue|whisper(s|ing|ed)?|narrates|narrated|"
     r"recit(e|es|ing|ed|ation|ations)|preach(es|ing|er)?|sermon(s)?|commentary|interview(s)?|podcast(s)?", "voice"),
    (r"lyrics?", "voice"),
    (r"a ?cap+el+a", "voice"),
    (r"yodel(s|ing|ling)?|beatbox(ing)?|scat(ting)?|falsetto|ad-?libs?", "voice"),
    (r"shout(s|ing|ed)?|scream(s|ing|ed)?|yell(s|ing|ed)?|growl(s|ing)?|grunt(s|ing)?|laugh(s|ing|ter)?|"
     r"cheer(s|ing|ed)?|giggl(e|es|ing)|moan(s|ing)?|wail(s|ing)?|"
     r"ooh(s)?|aah(s)?", "voice"),
    (r"hum(s|ming|med)?", "uncertain"),
    (r"talk ?box|vocoder(s|ed)?|auto-?tune(d)?|lyrical|voice-?like|vocal-?like|human-?like", "uncertain"),
    # v2 (2026-12-15, independent review M1): duets, hymns, nursery rhymes, counting aloud, crowds, vocables, mantras
    (r"duets?|hymn(s|al)?|nursery rhymes?|rhymes?|rhyming|counting|counts? (aloud|out loud|off)|count-?in|"
     r"crowds?|vocables?|mantras?|mumbl(e|es|ing)|babbl(e|es|ing)|whoop(s|ing)?", "uncertain"),
]
NOT_VOICE_CONTEXT = re.compile(r"\b(speakers?|loud ?speakers?|voicings?|voiced|singular|singularly|single|singles|"
                               r"chorus effect|\w+-speaking)\b", re.I)
HUM_NOISE = re.compile(r"\b(noise|electric(al)?|amp(lifier)?s?|static|buzz(ing)?|engine|machine|drone|ground|mains|"
                       r"hiss|fridge|motor)\b", re.I)
NEGATORS = re.compile(r"\b(no|without|not|never|none|lack(s|ing)?|zero|nor)\b|n't\b", re.I)
NEG_PHRASE = re.compile(r"\b(absence of|devoid of|free of|instead of|in place of)\b", re.I)
POST_NEG = re.compile(r"^\W*(are|is|were|was)?\s*(absent|missing|not present|nowhere|lacking)", re.I)
SELF_NEG = re.compile(r"\b(non-?vocal|vocal-?free|vocalless|voiceless|no-vocals?|instrumental-only)\b", re.I)
VOICE_RE = [(re.compile(r"\b(" + p + r")\b", re.I), k) for p, k in VOICE]


def _sentences(text):
    return [s for s in re.split(r"(?<=[.;!?])\s+|\n+", text) if s.strip()]


def classify(caption):
    """-> dict(requires_voice: bool, mentions: [...], negated: [...], uncertain: [...])."""
    mentions, negated, uncertain, hum_noise = [], [], [], []
    for sent in _sentences(caption):
        masked = NOT_VOICE_CONTEXT.sub(lambda m: "_" * len(m.group(0)), sent)
        masked = SELF_NEG.sub(lambda m: "#" * len(m.group(0)), masked)
        for rx, kind in VOICE_RE:
            for m in rx.finditer(masked):
                word = m.group(0)
                before = masked[:m.start()].split()[-5:]
                after = masked[m.end():m.end() + 40]
                window = " ".join(sent.split()[max(0, len(masked[:m.start()].split()) - 6):
                                               len(masked[:m.start()].split()) + 6])
                if (any(NEGATORS.search(w) for w in before) or NEG_PHRASE.search(" ".join(before))
                        or POST_NEG.search(after)):
                    negated.append(window)
                    continue
                k = kind
                if word.lower().startswith("hum"):
                    ctx = masked[max(0, m.start() - 40):m.end() + 40]
                    if HUM_NOISE.search(ctx) or re.match(r"\s+of\b", masked[m.end():]):
                        hum_noise.append(window)  # electrical / instrument hum: flagged, not counted as voice
                        continue
                    k = "uncertain"
                (uncertain if k == "uncertain" else mentions).append(window)
    # uncertain mentions count as voice (conservative); instrument / electrical hum does not
    return {"requires_voice": bool(mentions or uncertain), "mentions": mentions,
            "negated": negated, "uncertain": uncertain, "hum_noise": hum_noise}


def select_instrumental(ordered_rows, n, decisions):
    """First n rows (in the split's existing fixed order) whose caption does not require voice."""
    return [r for r in ordered_rows if not decisions[r["example_id"]]["requires_voice"]][:n]


def code_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("out")
    ap.add_argument("--final-test-authorised", action="store_true")
    a = ap.parse_args()
    if FROZEN in a.manifest and not a.final_test_authorised:
        raise PermissionError("final test set is frozen; opening it needs the user's explicit authorisation")
    rows = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    dec = {r["example_id"]: classify(r["caption"]) for r in rows}
    n_ex = sum(d["requires_voice"] for d in dec.values())
    out = {"version": VERSION, "code_sha256": code_sha256(), "manifest": Path(a.manifest).name,
           "n": len(rows), "n_requires_voice": n_ex, "n_instrumental": len(rows) - n_ex,
           "n_with_negated_mention": sum(bool(d["negated"]) for d in dec.values()),
           "n_with_uncertain_mention": sum(bool(d["uncertain"]) for d in dec.values()),
           "n_with_hum_noise": sum(bool(d["hum_noise"]) for d in dec.values()),
           "decisions": dec}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{out['manifest']}: n={out['n']} requires_voice={n_ex} instrumental={out['n_instrumental']} "
          f"negated={out['n_with_negated_mention']} uncertain={out['n_with_uncertain_mention']}")


if __name__ == "__main__":
    main()
