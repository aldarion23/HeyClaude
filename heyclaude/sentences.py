"""Turn Claude's streamed reply text into clean sentences that can be spoken one by one."""
import re

CODE_BLOCK_NOTE = "There's a code block I'll skip."
_FENCE = "```"

# A period after these never ends a sentence ("Dr. Smith").
_TITLES = {"dr", "mr", "mrs", "ms", "prof", "st"}
# A period after these ends a sentence only when a capital letter follows ("etc. Then").
_ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "approx"}

_END = re.compile(r"[.!?]+(?=\s)")
_LAST_WORD = re.compile(r"([A-Za-z][A-Za-z.]*)$")
_LIST_NUMBER = re.compile(r"\s*\d+$")
_MARKER = re.compile(r"^\s*(?:#+|[-*+]|\d+\.)\s+")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_SPEAKABLE = re.compile(r"[A-Za-z0-9]")


def _clean(piece: str) -> str:
    piece = _MARKER.sub("", piece.strip())
    piece = _LINK.sub(r"\1", piece)
    piece = piece.replace("**", "").replace("__", "").replace("`", "").replace("*", "")
    piece = re.sub(r"\s+", " ", piece).strip()
    return piece if _SPEAKABLE.search(piece) else ""


class SentenceBuffer:
    def __init__(self) -> None:
        self._buf = ""
        self._in_code = False

    def feed(self, chunk: str) -> list[str]:
        """Add reply text; return the sentences that are now complete."""
        self._buf += chunk
        out: list[str] = []
        while True:
            if self._in_code:
                close = self._buf.find(_FENCE)
                if close < 0:
                    self._buf = self._buf[-2:]          # keep a possibly half-arrived fence
                    break
                self._buf = self._buf[close + len(_FENCE):]
                self._in_code = False
                continue
            cut = self._next_cut()
            if cut is None:
                break
            end, is_fence = cut
            piece, self._buf = self._buf[:end], self._buf[end:]
            if is_fence:
                self._buf = self._buf[len(_FENCE):]
                self._in_code = True
            cleaned = _clean(piece)
            if cleaned:
                out.append(cleaned)
            if is_fence:
                out.append(CODE_BLOCK_NOTE)
        return out

    def flush(self) -> list[str]:
        """The reply is over; return whatever is left."""
        rest, self._buf = self._buf, ""
        if self._in_code:
            self._in_code = False
            return []
        cleaned = _clean(rest)
        return [cleaned] if cleaned else []

    def _next_cut(self) -> tuple[int, bool] | None:
        """Where the next piece ends, and whether a code fence starts there."""
        buf = self._buf
        fence = buf.find(_FENCE)
        newline = buf.find("\n")
        limit = min(p for p in (fence, newline, len(buf)) if p >= 0)
        sentence_end = self._sentence_end(buf, limit)
        if sentence_end == -2:                # undecided until more text arrives
            return None
        if sentence_end >= 0:
            return sentence_end, False
        if limit == len(buf):
            return None
        if limit == fence:
            return fence, True
        return newline + 1, False

    @staticmethod
    def _sentence_end(buf: str, limit: int) -> int:
        """Index just past the first real sentence end before `limit`; -1 if none; -2 if undecided."""
        for match in _END.finditer(buf, 0, min(limit + 1, len(buf))):
            if match.start() >= limit:
                break
            before = buf[:match.start()]
            if match.group() == ".":
                if _LIST_NUMBER.fullmatch(before.rsplit("\n", 1)[-1]):
                    continue                  # "1." list marker
                word = _LAST_WORD.search(before)
                last = word.group(1).lower() if word else ""
                if last in _TITLES:
                    continue
                if last in _ABBREVIATIONS:
                    following = buf[match.end():].lstrip()
                    if not following:
                        return -2
                    if not following[0].isupper():
                        continue
            return match.end()
        return -1
