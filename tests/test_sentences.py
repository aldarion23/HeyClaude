from heyclaude.sentences import SentenceBuffer


def speak(*chunks: str) -> list[str]:
    buf = SentenceBuffer()
    out = []
    for chunk in chunks:
        out += buf.feed(chunk)
    return out + buf.flush()


def test_sentences_are_released_as_soon_as_they_are_complete():
    buf = SentenceBuffer()
    assert buf.feed("Hello the") == []
    assert buf.feed("re. How are") == ["Hello there."]
    assert buf.feed(" you? Fine") == ["How are you?"]
    assert buf.flush() == ["Fine"]
    assert buf.flush() == []


def test_a_decimal_number_does_not_end_a_sentence():
    assert speak("It costs 3.50 euros. Okay.") == ["It costs 3.50 euros.", "Okay."]


def test_a_decimal_split_across_chunks_does_not_end_a_sentence():
    assert speak("It costs 3.", "50 euros.") == ["It costs 3.50 euros."]


def test_abbreviations_do_not_end_a_sentence():
    assert speak("See e.g. the docs, Dr. Smith and Mr. Jones etc. are there. Done.") == [
        "See e.g. the docs, Dr. Smith and Mr. Jones etc. are there.", "Done."]


def test_markdown_is_removed():
    assert speak("**Bold** and `code` and [link](http://x.y) here.") == ["Bold and code and link here."]


def test_list_markers_and_headings_are_dropped_and_lines_end_sentences():
    assert speak("# Title\n- first item\n* second item\n1. third item\n") == [
        "Title", "first item", "second item", "third item"]


def test_a_code_block_is_replaced_by_one_spoken_note():
    text = "Here it is.\n```python\nprint('hi')\nx = 1.5\n```\nThat's all."
    assert speak(text) == ["Here it is.", "There's a code block I'll skip.", "That's all."]


def test_a_code_block_split_across_chunks():
    assert speak("Look:\n``", "`\ncode. more.\n`", "``\nDone.") == [
        "Look:", "There's a code block I'll skip.", "Done."]


def test_empty_pieces_are_never_returned():
    assert speak("  \n\n  ", "...", "\n") == []


def test_exclamation_and_question_marks_end_sentences():
    assert speak("Great! Really? Yes.") == ["Great!", "Really?", "Yes."]
