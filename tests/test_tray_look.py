import pytest

from heyclaude.ports import State
from heyclaude.tray import look


@pytest.mark.parametrize("state, color, tooltip", [
    (State.ASLEEP, "#808080", "Hey Claude - asleep"),
    (State.LISTENING, "#2e9e4f", "Hey Claude - listening"),
    (State.THINKING, "#e0a020", "Hey Claude - thinking"),
    (State.SPEAKING, "#e0a020", "Hey Claude - speaking"),
    (State.ERROR, "#c0392b", "Hey Claude - microphone problem"),
])
def test_each_state_has_its_colour_and_tooltip(state, color, tooltip):
    assert look(state) == (color, tooltip)
