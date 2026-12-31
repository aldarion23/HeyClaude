from heyclaude.overlay import keep_on_screen, tail

SCREEN = (0, 0, 1920, 1080)


def test_a_short_text_is_shown_whole():
    assert tail("Four.", limit=20) == "Four."


def test_a_long_text_shows_its_end_from_a_whole_word():
    assert tail("one two three four five", limit=12) == "… four five"


def test_a_long_text_without_spaces_is_still_cut():
    assert tail("abcdefghij", limit=4) == "… ghij"


def test_a_window_inside_the_screen_stays_where_it_is():
    assert keep_on_screen(100, 200, 520, 80, SCREEN) == (100, 200)


def test_a_window_that_grew_past_the_bottom_moves_up_just_enough():
    assert keep_on_screen(100, 1050, 520, 80, SCREEN) == (100, 1000)


def test_a_window_left_on_a_monitor_that_is_gone_comes_back():
    assert keep_on_screen(-2500, -300, 520, 80, SCREEN) == (0, 0)
    assert keep_on_screen(5000, 5000, 520, 80, SCREEN) == (1400, 1000)


def test_a_second_monitor_on_the_left_counts_as_screen():
    assert keep_on_screen(-1500, 100, 520, 80, (-1920, 0, 1920, 1080)) == (-1500, 100)



# ---- when the text is on screen ---------------------------------------------------------

from heyclaude.overlay import HIDE_AFTER_REPLY_MS, HIDE_AFTER_SLEEP_MS, Showing
from heyclaude.ports import State


def test_nothing_is_shown_while_asleep_at_start():
    assert not Showing().visible


def test_the_text_stays_while_claude_thinks_and_speaks():
    s = Showing()
    assert s.on_state(State.LISTENING) == HIDE_AFTER_REPLY_MS
    s.on_text()
    assert s.on_state(State.THINKING) is None and s.visible
    assert s.on_state(State.SPEAKING) is None and s.visible


def test_the_text_goes_away_five_seconds_after_the_answer():
    s = Showing()
    s.on_state(State.SPEAKING)
    assert s.on_state(State.LISTENING) == 5000 and s.visible
    s.timer_fired()
    assert not s.visible


def test_the_text_comes_back_with_the_next_question():
    s = Showing()
    s.on_state(State.LISTENING)
    s.timer_fired()
    s.on_text()
    assert s.visible
    assert s.on_state(State.THINKING) is None and s.visible


def test_saying_thanks_hides_it_at_once_and_it_stays_hidden_while_listening():
    s = Showing()
    s.on_state(State.SPEAKING)
    s.on_state(State.LISTENING)
    s.dismiss()
    assert not s.visible
    assert s.on_state(State.LISTENING) is None and not s.visible


def test_falling_asleep_leaves_the_last_words_for_a_moment():
    s = Showing()
    s.on_state(State.SPEAKING)
    assert s.on_state(State.ASLEEP) == HIDE_AFTER_SLEEP_MS and s.visible
    s.timer_fired()
    assert not s.visible


def test_falling_asleep_after_it_was_hidden_shows_nothing():
    s = Showing()
    s.on_state(State.LISTENING)
    s.timer_fired()
    assert s.on_state(State.ASLEEP) is None and not s.visible


def test_waking_up_shows_it_again():
    s = Showing()
    s.on_state(State.LISTENING)
    s.timer_fired()
    s.on_state(State.ASLEEP)
    assert s.on_state(State.LISTENING) == HIDE_AFTER_REPLY_MS and s.visible
