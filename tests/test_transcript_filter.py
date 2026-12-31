import pytest

from heyclaude.transcriber import clean


@pytest.mark.parametrize("text", ["Thank you.", "Thanks for watching!", "you", ".", " Thank you for watching. ", "Bye."])
def test_typical_invented_phrases_are_dropped_when_speech_is_doubtful(text):
    assert clean(text, no_speech_prob=0.6, avg_logprob=-0.4) == ""


def test_thank_you_is_kept_when_clearly_spoken():
    assert clean("Thank you.", no_speech_prob=0.05, avg_logprob=-0.2) == "Thank you."


def test_anything_is_dropped_when_almost_certainly_not_speech():
    assert clean("Open the file please.", no_speech_prob=0.85, avg_logprob=-0.3) == ""


def test_anything_is_dropped_when_recognition_confidence_is_very_low():
    assert clean("Open the file please.", no_speech_prob=0.1, avg_logprob=-1.3) == ""


def test_normal_speech_is_kept_and_trimmed():
    assert clean("  What's the weather?  ", no_speech_prob=0.02, avg_logprob=-0.2) == "What's the weather?"


@pytest.mark.parametrize("text", ["", "   ", "...", "♪"])
def test_text_without_words_is_dropped(text):
    assert clean(text, no_speech_prob=0.0, avg_logprob=0.0) == ""
