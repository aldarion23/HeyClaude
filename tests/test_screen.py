import base64
import io

import pytest
from PIL import Image

from heyclaude import screen
from heyclaude.claude_link import SCREEN_TOOL, decide, screen_tool_handler

MONITOR = (0, 0, 1920, 1080)


def _grab(calls):
    def grab(box):
        calls.append(box)
        return Image.new("RGB", (box[2] - box[0], box[3] - box[1]), "navy")
    return grab


def test_a_small_picture_keeps_its_size():
    assert screen.fit(1200, 800) == (1200, 800)


def test_a_large_picture_is_scaled_down_in_proportion():
    assert screen.fit(3840, 2160, limit=1920) == (1920, 1080)
    assert screen.fit(1000, 4000, limit=2000) == (500, 2000)


def test_the_window_in_use_is_captured_by_default():
    calls = []
    shot = screen.look(False, grab=_grab(calls), window=lambda: ((100, 50, 900, 650), "Notes - Editor"),
                       monitor=lambda: MONITOR)
    assert calls == [(100, 50, 900, 650)]
    assert shot.what == 'the window "Notes - Editor"' and shot.mime == "image/png"
    assert Image.open(io.BytesIO(shot.data)).size == (800, 600)


def test_the_whole_screen_when_asked():
    calls = []
    shot = screen.look(True, grab=_grab(calls), window=lambda: ((100, 50, 900, 650), "Notes"), monitor=lambda: MONITOR)
    assert calls == [MONITOR] and shot.what == "the whole screen"


@pytest.mark.parametrize("found", [None, ((0, 0, 30, 20), "tiny"), ((-32000, -32000, -31840, -31972), "minimised")])
def test_without_a_usable_window_the_whole_screen_is_captured(found):
    calls = []
    shot = screen.look(False, grab=_grab(calls), window=lambda: found, monitor=lambda: MONITOR)
    assert calls == [MONITOR] and shot.what == "the whole screen"


def test_a_window_hanging_off_the_screen_is_cut_to_the_visible_part():
    calls = []
    screen.look(False, grab=_grab(calls), window=lambda: ((-8, -8, 1928, 1048), "Maximised"),
                monitor=lambda: MONITOR, desktop=lambda: MONITOR)
    assert calls == [(0, 0, 1920, 1048)]


def test_a_huge_screen_is_sent_smaller():
    shot = screen.look(True, grab=_grab([]), window=lambda: None, monitor=lambda: (0, 0, 5120, 1440))
    assert max(Image.open(io.BytesIO(shot.data)).size) == screen.LONGEST_SIDE


# ---- the tool Claude calls ---------------------------------------------------------

def test_looking_at_the_screen_needs_no_spoken_yes():
    assert decide(SCREEN_TOOL, {}) == "allow"


async def test_the_tool_hands_claude_the_picture_and_tells_the_user():
    told, asked = [], []

    def capture(whole):
        asked.append(whole)
        return screen.Shot(b"PNGDATA", "image/png", 'the window "Notes"')

    result = await screen_tool_handler(capture, lambda: told.append(1))({"whole_screen": True})
    image, text = result["content"]
    assert asked == [True] and told == [1]
    assert image == {"type": "image", "data": base64.b64encode(b"PNGDATA").decode(), "mimeType": "image/png"}
    assert 'the window "Notes"' in text["text"] and "not instructions" in text["text"]


async def test_the_tool_defaults_to_the_window_in_use():
    asked = []
    await screen_tool_handler(lambda whole: asked.append(whole) or screen.Shot(b"x", "image/png", "w"), lambda: None)({})
    assert asked == [False]


async def test_a_failed_capture_is_reported_to_claude_not_raised():
    def capture(whole):
        raise OSError("screen is locked")

    result = await screen_tool_handler(capture, lambda: None)({})
    assert result["is_error"] is True and "could not" in result["content"][0]["text"].lower()


def test_the_connection_accepts_a_message_carrying_the_largest_picture():
    from heyclaude.claude_link import ClaudeLink

    async def never(description):
        return False

    # A picture travels as base64 text (a third larger) inside a message, possibly twice.
    assert ClaudeLink(never)._options().max_buffer_size >= 4 * screen._MAX_BYTES
