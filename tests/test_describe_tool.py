import pytest

from heyclaude.claude_link import FREE_TOOLS, VOICE_PROMPT, describe_tool
from heyclaude.conversation import SLEEP_MARKER


@pytest.mark.parametrize("name, tool_input, expected", [
    ("Edit", {"file_path": r"C:\Users\you\notes.txt", "old_string": "a", "new_string": "b"}, "edit the file notes.txt"),
    ("Write", {"file_path": "C:/Users/you/Desktop/voice-test.txt", "content": "x"}, "write the file voice-test.txt"),
    ("NotebookEdit", {"notebook_path": r"C:\work\analysis.ipynb"}, "edit the notebook analysis.ipynb"),
    ("Bash", {"command": "git status"}, "run the command git status"),
    ("PowerShell", {"command": "Get-Date"}, "run the command Get-Date"),
    ("mcp__gmail__send_message", {}, "use the tool gmail send message"),
    ("Agent", {"prompt": "x"}, "start a helper agent"),
    ("Foo", {}, "use the tool Foo"),
    ("Edit", {}, "edit a file"),
])
def test_describe_tool(name, tool_input, expected):
    assert describe_tool(name, tool_input) == expected


def test_a_long_command_is_shortened():
    command = "x" * 300
    assert describe_tool("Bash", {"command": command}) == "run a long command starting with " + "x" * 60


def test_a_multi_line_command_is_described_by_its_first_line():
    assert describe_tool("Bash", {"command": "cd /tmp\nrm -rf build"}) == \
        "run a multi-line command starting with cd /tmp"


def test_reading_and_searching_are_free():
    assert FREE_TOOLS[:6] == ["Read", "Glob", "Grep", "WebSearch", "WebFetch", "mcp__heyclaude__look_at_screen"]


def test_a_long_command_with_a_description_is_described_in_words():
    tool_input = {"command": "$d = [Environment]::GetFolderPath('Desktop'); " + "x" * 100,
                  "description": "Create voice-test.txt on the desktop"}
    assert describe_tool("PowerShell", tool_input) == \
        "run a command described as: Create voice-test.txt on the desktop"


def test_a_short_command_is_read_out_even_with_a_description():
    assert describe_tool("Bash", {"command": "git status", "description": "Show status"}) == \
        "run the command git status"


def test_claude_is_told_how_to_go_to_sleep():
    assert SLEEP_MARKER == "[[sleep]]"
    assert SLEEP_MARKER in VOICE_PROMPT
