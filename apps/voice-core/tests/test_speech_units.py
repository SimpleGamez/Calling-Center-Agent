import pytest

from voicecore.audio.tones import silence, tone
from voicecore.speech.asr_sherpa import clean
from voicecore.speech.chunker import ClauseChunker
from voicecore.speech.textnorm import normalize_for_speech, number_words, ordinal_words
from voicecore.speech.vad import EnergyVAD


@pytest.mark.parametrize(
    "src,expected",
    [
        ("Your order 472918 shipped.", "Your order four seven two nine one eight shipped."),
        ("Call 98765 43210 today", "Call nine eight seven six five four three two one zero today"),
        ("See you at 3:30 pm", "See you at three thirty p m"),
        ("Opens at 10:05", "Opens at ten oh five"),
        ("At 11:00 sharp", "At eleven o'clock sharp"),
        ("It costs Rs 1,200.", "It costs one thousand two hundred rupees."),
        ("Pay ₹500 now", "Pay five hundred rupees now"),
        ("on the 15th", "on the fifteenth"),
        ("**Sure!** Here:\n- item", "Sure! Here: item"),
        ("Version 2.5 has 3 fixes", "Version two point five has three fixes"),
    ],
)
def test_normalize_for_speech(src, expected):
    assert normalize_for_speech(src) == expected


def test_hindi_digits_read_in_hindi():
    assert normalize_for_speech("ऑर्डर 4729 है") == "ऑर्डर चार सात दो नौ है"


def test_number_words():
    assert number_words(0) == "zero"
    assert number_words(45) == "forty five"
    assert number_words(1999) == "one thousand nine hundred ninety nine"
    assert number_words(250000) == "two lakh fifty thousand"
    assert ordinal_words(21) == "twenty first"
    assert ordinal_words(30) == "thirtieth"


def test_chunker_first_clause_fast_path():
    c = ClauseChunker()
    out = []
    for tok in "Sure, I can help with that. Your order shipped yesterday and arrives Thursday.".split(" "):
        out += c.push(tok + " ")
    out += c.flush()
    assert out[0] == "Sure, I can help with that."  # sentence end beats a too-short comma clause
    assert out[1] == "Your order shipped yesterday and arrives Thursday."


def test_chunker_soft_break_and_hindi_danda():
    c = ClauseChunker()
    out = c.push("I'm sorry about the trouble today, a technician will call you")
    assert out == ["I'm sorry about the trouble today,"]
    assert ClauseChunker().push("आपका ऑर्डर भेज दिया गया है। ") == ["आपका ऑर्डर भेज दिया गया है।"]


def test_chunker_long_run_without_punctuation():
    c = ClauseChunker(max_words=10)
    out = c.push(" ".join(["word"] * 25) + " ")
    assert out and all(len(o.split()) <= 10 for o in out)


def test_asr_clean_strips_language_tag():
    assert clean("Hello there. <|en|>") == ("Hello there.", "en")
    assert clean("मेरा ऑर्डर [hi]") == ("मेरा ऑर्डर", "hi")
    assert clean("hi  there") == ("hi there", "en")


def _frames(pcm: bytes):
    return [pcm[i : i + 640] for i in range(0, len(pcm), 640)]


def test_vad_detects_utterance_with_preroll():
    v = EnergyVAD(end_silence_ms=400, preroll_ms=400)
    events = []
    audio = silence(600) + tone(300, 800, amp=0.3) + silence(800)
    for f in _frames(audio):
        e = v.process(f)
        if e:
            events.append(e)
            if e.kind == "speech_start":
                pre = v.take_preroll()
                assert len(pre) == 400 // 20 * 640  # full 400 ms pre-roll incl. onset
    assert [e.kind for e in events] == ["speech_start", "speech_end"]
    assert 700 <= events[1].speech_ms <= 900
    assert abs(events[0].t_ms - 600) <= 40


def test_vad_ignores_click_and_adapts_to_noise():
    v = EnergyVAD(min_speech_ms=200)
    evs = [v.process(f) for f in _frames(silence(400) + tone(300, 80, amp=0.3) + silence(800))]
    ends = [e for e in evs if e and e.kind == "speech_end"]
    assert ends and ends[0].speech_ms < 0  # flagged as noise
    v2 = EnergyVAD()
    import numpy as np

    rng = np.random.default_rng(1)
    noise = (rng.normal(0, 600, 16000 * 2)).astype("<i2").tobytes()  # constant line hiss
    assert not any(v2.process(f) for f in _frames(noise))
