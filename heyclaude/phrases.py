"""Recognise the few spoken commands: wake, sleep, stop, yes, no."""
import re
from enum import Enum


class Intent(Enum):
    WAKE = "wake"
    SLEEP = "sleep"
    STOP = "stop"
    YES = "yes"
    NO = "no"
    NONE = "none"


# How speech recognition tends to spell "Claude": c/k/g + l + vowels + d/t, e.g. cloud, clod,
# klaut, clawed, clyde, clot, glaude. Not clara, class, close, clear.
_NAME = re.compile(r"(?:c|k|g)l[aeiouwy]+(?:d|t)+e?(?:'?s)?")
_GREETINGS = {"hey", "hi", "hay", "hej", "heh", "hei", "ok", "okay"}


class _Names:
    def __contains__(self, word: str) -> bool:
        return _NAME.fullmatch(word) is not None


_NAMES = _Names()
# Only a clear yes: no "okay" or "sure", which people say in passing.
_YES = {"yes", "yeah", "yep", "yes please", "do it", "go ahead", "yes do it", "yes go ahead"}
_NO = {"no", "nope", "no thanks", "no thank you", "don't", "do not", "don't do it", "cancel"}
_MAX_WORDS_AFTER_SLEEP = 2

_WORD = re.compile(r"[a-z0-9']+")


def classify(text: str) -> tuple[Intent, str]:
    """Return (intent, remainder). Remainder is what followed the wake phrase for WAKE,
    the full text for NONE, and empty otherwise."""
    if not text.strip():
        return Intent.NONE, ""
    matches = list(_WORD.finditer(text.lower().replace("\u2019", "'")))
    words = [m.group() for m in matches]

    greeted = bool(words) and words[0] in _GREETINGS
    start = 1 if greeted else 0            # index of the name, if there is one
    named = len(words) > start and words[start] in _NAMES
    after = words[start + 1:] if named else []

    # The name is easily clipped or misheard, so "go to sleep" counts with no name or with
    # any single word in its place ("Klaut, go to sleep").
    command = words[start:]
    if command[:3] != ["go", "to", "sleep"]:
        command = command[1:]
    if command[:3] == ["go", "to", "sleep"] and len(command) - 3 <= _MAX_WORDS_AFTER_SLEEP:
        return Intent.SLEEP, ""
    if (named and after == ["stop"]) or words == ["stop"]:
        return Intent.STOP, ""          # a bare "stop" counts: the name is easily clipped
    if greeted and named:
        rest = text[matches[start].end():].lstrip(" \t,.!?;:-")
        return Intent.WAKE, rest.strip()
    joined = " ".join(words)
    if joined in _YES:
        return Intent.YES, ""
    if joined in _NO:
        return Intent.NO, ""
    return Intent.NONE, text


class Answer(Enum):
    YES = "yes"
    YES_TO_ALL = "yes to all"
    NO = "no"
    UNCLEAR = "unclear"


_YES_STARTS = {"yes", "yeah", "yep", "yup"}
_NEGATIONS = {"no", "nope", "nah", "not", "don't", "dont", "never", "cancel", "stop", "wait"}
_MAX_ANSWER_WORDS = 8


def answer(text: str) -> Answer:
    """What this means as the answer to an open yes/no question. Any word of refusal makes it a
    no. A yes may be longer than in classify ("Yes, yes", "Yeah, go ahead"), and "yes to all" or
    "yes, always" answers every further question of the same reply. Anything else is unclear,
    which is neither: the question stays open."""
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    if any(word in _NEGATIONS for word in words):
        return Answer.NO
    short_yes = bool(words) and words[0] in _YES_STARTS and len(words) <= _MAX_ANSWER_WORDS
    if not (short_yes or " ".join(words) in _YES):
        return Answer.UNCLEAR
    to_all = "always" in words or any(a in ("to", "for") and b in ("all", "everything")
                                      for a, b in zip(words, words[1:]))
    return Answer.YES_TO_ALL if to_all else Answer.YES


def spot(text: str) -> Intent:
    """Find "<name> stop" or "<name> go to sleep" anywhere in the text. Used while Claude is
    speaking, when the command arrives mixed into other sound; the name is required."""
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    for i, word in enumerate(words):
        if word not in _NAMES:
            continue
        if words[i + 1:i + 4] == ["go", "to", "sleep"]:
            return Intent.SLEEP
        if words[i + 1:i + 2] == ["stop"]:
            return Intent.STOP
    return Intent.NONE


_THANKS = {"ok", "okay", "thanks", "thank you", "ok thanks", "okay thanks", "ok thank you", "okay thank you",
           "thanks a lot", "thank you very much", "cheers"}


def is_thanks(text: str) -> bool:
    """Just "OK" or "Thank you" (the name may follow): nothing to answer."""
    words = _WORD.findall(text.lower())
    if words and _NAME.fullmatch(words[-1]):
        words = words[:-1]
    return " ".join(words) in _THANKS


def is_name_only(text: str) -> bool:
    """Just "Claude" with nothing else: not worth sending as a message."""
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    return len(words) == 1 and words[0] in _NAMES


def is_stop_like(text: str) -> bool:
    """One or two words ending in "stop" ("Pod stop"): the name was misheard. Only meant to be
    used while a reply is in progress, when there is something to stop."""
    words = _WORD.findall(text.lower().replace("\u2019", "'"))
    return 1 <= len(words) <= 2 and words[-1] == "stop"


def find_wake(text: str) -> tuple[bool, str]:
    """While asleep: is the wake phrase anywhere in this? Returns (found, what followed it).
    It may come at the end of other talk ("...okay bye. Hey Claude"), and the name alone
    counts when it is the whole utterance (the greeting is easily clipped)."""
    matches = list(_WORD.finditer(text.lower().replace("\u2019", "'")))
    words = [m.group() for m in matches]
    if len(words) == 1 and words[0] in _NAMES:
        return True, ""
    for i in range(len(words) - 1):
        if words[i] in _GREETINGS and words[i + 1] in _NAMES:
            rest = text[matches[i + 1].end():].lstrip(" \t,.!?;:-").strip()
            return True, rest
    return False, ""
