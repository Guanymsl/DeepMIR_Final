"""Unit tests for instrumental_filter (v2). Hand-written sentences only (no dataset captions).
run: python -m pytest -q test_instrumental_filter.py   (or python test_instrumental_filter.py)"""
import instrumental_filter as f

VOICE = [
    "A male vocalist sings over an acoustic guitar.", "A female singer performs a soulful ballad.",
    "The song features rap verses over a trap beat.", "A choir sings in harmony.", "Monks are chanting softly.",
    "Someone is humming a melody.", "A man narrates over soft piano.", "A woman narrated the story with music behind her.",
    "This is a duet between two singers.", "A hymn performed by a congregation.", "A nursery rhyme for children.",
    "A man is counting aloud over a beat.", "The crowd is cheering loudly.", "Vocal samples are chopped over the drums.",
    "An a cappella group performs.", "Spoken words over an ambient pad.", "The vocals are processed with a vocoder.",
    "A preacher delivers a sermon with organ accompaniment.", "Background music for an interview.",
    "There are backing vocals and lyrics about love.",
]
INSTR = [
    "Solo piano. There are no vocals.", "An instrumental version of a pop song with drums and bass.",
    "Electric guitar riffs without vocals.", "This track has no singing, only strings and percussion.",
    "Ambient synth pad with soft drums.", "A jazz trio of piano, bass and drums.",
    "The deep hum of the didgeridoo over percussion.", "An orchestral piece with brass and timpani.",
    "Lo-fi beat with vinyl crackle and a mellow piano.", "Instrumental hip hop beat with a boom bap groove.",
    "A string quartet plays a slow movement.", "Electronic dance track, vocal-free, with a heavy kick.",
    "Acoustic guitar fingerpicking; voice absent.",
]


def test_voice_prompts_excluded():
    bad = [s for s in VOICE if not f.classify(s)["requires_voice"]]
    assert not bad, bad


def test_instrumental_prompts_kept():
    bad = [s for s in INSTR if f.classify(s)["requires_voice"]]
    assert not bad, bad


def test_version_and_final_refusal():
    assert f.VERSION == "instrumental_filter_v2"


if __name__ == "__main__":
    test_voice_prompts_excluded(); test_instrumental_prompts_kept(); test_version_and_final_refusal(); print("ALL PASS")
