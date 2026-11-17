"""Split a streaming LLM reply into speakable clauses (TTS runs per clause).

First-chunk fast path: the first clause is released as soon as it is plausibly complete
(sentence end, or a comma after >= `first_min_words` words), so TTS can start early. Later
clauses prefer sentence boundaries, to keep prosody natural and limit TTS calls.
"""

from __future__ import annotations

import re

_SENT_END = re.compile(r"[.!?।]+[\"')\]]*(\s|$)")
_SOFT = re.compile(r"[,;:—–]\s")


class ClauseChunker:
    def __init__(self, first_min_words: int = 3, min_words: int = 6, max_words: int = 28) -> None:
        self.first_min_words = first_min_words
        self.min_words = min_words
        self.max_words = max_words
        self._buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        self._buf += delta
        out = []
        while True:
            c = self._cut()
            if c is None:
                break
            out.append(c)
        return out

    def flush(self) -> list[str]:
        rest = self._buf.strip()
        self._buf = ""
        if rest:
            self.emitted += 1
            return [rest]
        return []

    def _cut(self) -> str | None:
        b = self._buf
        m = _SENT_END.search(b)
        if m and len(b[: m.end()].split()) >= 1:
            return self._take(m.end())
        words = b.split()
        min_w = self.first_min_words if self.emitted == 0 else self.min_words
        if len(words) >= min_w:
            for s in _SOFT.finditer(b):
                if len(b[: s.end()].split()) >= min_w:
                    return self._take(s.end())
        if len(words) > self.max_words:
            # no punctuation for a long stretch: cut at the last space before max_words
            idx = len(" ".join(words[: self.max_words]))
            return self._take(idx)
        return None

    def _take(self, end: int) -> str | None:
        piece, self._buf = self._buf[:end].strip(), self._buf[end:]
        if not piece:
            return None
        self.emitted += 1
        return piece
