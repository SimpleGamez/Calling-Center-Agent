"""Spoken-form text normalization applied before TTS (never trust the LLM to verbalize).

* Long digit strings (IDs, phone numbers, OTPs, >= 4 digits) are read digit by digit:
  "472918" -> "four seven two nine one eight"
* Clock times: "3:30" -> "three thirty", "10:05" -> "ten oh five", "11:00" -> "eleven o'clock"
* Small numbers (< 1000) -> words; "1,200" / "2500" amounts -> words
* Currency: "Rs 500", "₹500", "INR 500" -> "500 rupees" (then words); "$20" -> "20 dollars"
* Ordinals: "15th" -> "fifteenth"
* Markdown / list symbols removed (a spoken reply must never read "asterisk").
Hindi (Devanagari) text is passed through except for digit handling.
"""

from __future__ import annotations

import re

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip
_HI_DIGITS = "शून्य एक दो तीन चार पाँच छह सात आठ नौ".split()


def number_words(n: int) -> str:
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else " " + _ONES[o])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if r == 0 else " " + number_words(r))
    if n < 100_000:
        th, r = divmod(n, 1000)
        return number_words(th) + " thousand" + ("" if r == 0 else " " + number_words(r))
    if n < 10_000_000:  # Indian numbering reads naturally for both locales at this size
        la, r = divmod(n, 100_000)
        return number_words(la) + " lakh" + ("" if r == 0 else " " + number_words(r))
    cr, r = divmod(n, 10_000_000)
    return number_words(cr) + " crore" + ("" if r == 0 else " " + number_words(r))


def ordinal_words(n: int) -> str:
    w = number_words(n)
    head, _, last = w.rpartition(" ")
    if last in _ORD:
        last = _ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return (head + " " + last).strip()


def digits_spoken(s: str, hindi: bool = False) -> str:
    table = _HI_DIGITS if hindi else _ONES
    return " ".join(table[int(c)] for c in s if c.isdigit())


def _time(m: re.Match) -> str:
    h, mi = int(m.group(1)), int(m.group(2))
    suffix = m.group(3) or ""
    suffix = {"am": " a m", "pm": " p m"}.get(suffix.lower().replace(".", "").replace(" ", ""), "")
    if mi == 0:
        return f"{number_words(h)} o'clock{suffix}"
    if mi < 10:
        return f"{number_words(h)} oh {number_words(mi)}{suffix}"
    return f"{number_words(h)} {number_words(mi)}{suffix}"


def _is_hindi(text: str) -> bool:
    return any("ऀ" <= ch <= "ॿ" for ch in text)


def normalize_for_speech(text: str) -> str:
    hindi = _is_hindi(text)
    t = text
    # strip markdown / list artefacts
    t = re.sub(r"[*_`#>|~]+", "", t)
    t = re.sub(r"^\s*(?:[-•]|\d+[.)])\s+", "", t, flags=re.M)
    t = re.sub(r"\s*\n+\s*", " ", t)
    # currency
    t = re.sub(r"(?:₹|\bRs\.?|\bINR)\s?([\d,]+(?:\.\d+)?)", r"\1 rupees", t, flags=re.I)
    t = re.sub(r"\$\s?([\d,]+(?:\.\d+)?)", r"\1 dollars", t)
    # times before generic numbers
    t = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s?([ap]\.?\s?m\b\.?))?", _time, t, flags=re.I)
    # ordinals
    t = re.sub(r"\b(\d{1,3})(st|nd|rd|th)\b", lambda m: ordinal_words(int(m.group(1))), t)
    # grouped amounts like 1,200 or 12,50,000 -> number
    t = re.sub(r"\b\d{1,3}(?:,\d{2,3})+\b", lambda m: number_words(int(m.group().replace(",", ""))), t)
    # long digit strings / spaced phone numbers -> digit by digit
    t = re.sub(r"\b\d(?:[\d ]*\d){3,}\b", lambda m: digits_spoken(m.group(), hindi), t)
    # remaining small numbers
    if not hindi:
        t = re.sub(r"\b\d+\.\d+\b", lambda m: m.group().replace(".", " point "), t)
        t = re.sub(r"\b\d{1,3}\b", lambda m: number_words(int(m.group())), t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t
