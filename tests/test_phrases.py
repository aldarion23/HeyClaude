import pytest

from heyclaude.phrases import Intent, classify, find_wake, is_name_only, spot

WAKE, SLEEP, STOP, YES, NO, NONE = Intent.WAKE, Intent.SLEEP, Intent.STOP, Intent.YES, Intent.NO, Intent.NONE


@pytest.mark.parametrize("text, expected", [
    ("Hey Claude", (WAKE, "")),
    ("Hey, Claude. What's the weather?", (WAKE, "What's the weather?")),
    ("hey cloud", (WAKE, "")),
    ("Hey Claud!", (WAKE, "")),
    ("Hey Clod", (WAKE, "")),
    ("Hi Claude", (WAKE, "")),
    ("Hey Klaud", (WAKE, "")),
    ("Hey Clawed", (WAKE, "")),
    ("Hey Klaut", (WAKE, "")),
    ("Hey Clyde.", (WAKE, "")),
    ("Hey Clot", (WAKE, "")),
    ("Hey Glaude", (WAKE, "")),
    ("Hey Claud's", (WAKE, "")),
    ("Hej Claude", (WAKE, "")),
    ("Hay Cloud, what time is it?", (WAKE, "what time is it?")),
    ("Hey Claude, open my notes", (WAKE, "open my notes")),
])
def test_wake_phrase_at_the_start_wakes(text, expected):
    assert classify(text) == expected


@pytest.mark.parametrize("text", [
    "I told him hey Claude is a tool",
    "Hey Clara",
    "Hey, close the door",
    "Claude is a nice name",
])
def test_similar_speech_does_not_wake(text):
    assert classify(text) == (NONE, text)


@pytest.mark.parametrize("text", [
    "Claude, go to sleep.",
    "cloud go to sleep",
    "Okay Claude, go to sleep now",
    "Hey Claude, go to sleep",
    "Claude go to sleep please",
    "go to sleep.",
    "Go to sleep now",
    "Klaut, go to sleep.",
    "Lord go to sleep",
    "Hey Clot, go to sleep",
])
def test_sleep_phrase(text):
    assert classify(text) == (SLEEP, "")


@pytest.mark.parametrize("text", [
    "I should go to sleep early",
    "Claude, go to sleep mode settings and turn them off",
])
def test_talking_about_sleep_is_not_the_sleep_phrase(text):
    assert classify(text) == (NONE, text)


@pytest.mark.parametrize("text", ["Claude, stop.", "Claude stop", "cloud, stop!", "Stop.", "Hey Claude, stop"])
def test_stop_phrase(text):
    assert classify(text) == (STOP, "")


def test_stop_with_more_words_is_a_normal_request():
    text = "Claude, stop the server on port 80"
    assert classify(text) == (NONE, text)


@pytest.mark.parametrize("text", ["Yes.", "yeah", "yep", "Yes please", "do it", "go ahead", "Yes, do it"])
def test_yes(text):
    assert classify(text) == (YES, "")


@pytest.mark.parametrize("text", ["No.", "nope", "no thanks", "don't", "No, thank you"])
def test_no(text):
    assert classify(text) == (NO, "")


@pytest.mark.parametrize("text", ["yes but only the first file", "no idea what you mean"])
def test_qualified_answers_are_not_yes_or_no(text):
    assert classify(text) == (NONE, text)


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_text(text):
    assert classify(text) == (NONE, "")


@pytest.mark.parametrize("text", ["okay", "Ok.", "Sure", "yup", "right"])
def test_filler_words_are_not_a_clear_yes(text):
    assert classify(text)[0] is NONE


@pytest.mark.parametrize("text, expected", [
    ("the keeper climbed Claude stop the stairs", STOP),
    ("and then he Claude, stop", STOP),
    ("walked along the cloud go to sleep shore", SLEEP),
    ("Hey Claude, go to sleep", SLEEP),
    ("he said stop and then go to sleep", NONE),
    ("Claude is a lighthouse keeper", NONE),
    ("", NONE),
])
def test_spotting_a_command_inside_other_speech_needs_the_name(text, expected):
    assert spot(text) is expected


@pytest.mark.parametrize("text, expected", [("Claude.", True), ("Hey Claude", False), ("cloud", True),
                                            ("Claude is nice", False), ("", False)])
def test_name_only(text, expected):
    assert is_name_only(text) is expected


@pytest.mark.parametrize("text", ["Hey Clara", "Hey class", "Hey close it", "Hey Clear", "Hey Lloyd", "Hey Clo"])
def test_names_that_merely_start_like_claude_do_not_wake(text):
    assert classify(text)[0] is NONE


@pytest.mark.parametrize("text, remainder", [
    ("Hey Claude", ""),
    ("Hey Claude, what's the weather?", "what's the weather?"),
    ("yeah okay bye. Hey Claude", ""),                       # said right after other talk, no pause
    ("so anyway, hey Klaut, open my notes", "open my notes"),
    ("Claude.", ""),                                         # the greeting was clipped
    ("Cloud", ""),
])
def test_finding_the_wake_phrase_while_asleep(text, remainder):
    assert find_wake(text) == (True, remainder)


@pytest.mark.parametrize("text", [
    "what time is it", "Claude is a nice name", "I like the cloud", "hey there", "hey Clara, come here", "",
    "we should ask Claude about it",
])
def test_ordinary_talk_does_not_wake(text):
    assert find_wake(text) == (False, "")
