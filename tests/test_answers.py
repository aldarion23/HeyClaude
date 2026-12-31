"""Answers to a spoken yes/no question."""
import asyncio

import pytest

from heyclaude.conversation import ASK_AGAIN
from heyclaude.phrases import Answer, answer
from tests.fakes import FakeClaude
from tests.test_conversation import Rig, ticks

QUESTION = "I'd like to edit the file notes.txt. Yes or no?"


@pytest.mark.parametrize("text", ["Yes.", "yeah", "Yep", "yup", "Yes, yes.", "Yes yes yes", "Yeah, go ahead",
                                  "Yes please", "do it", "go ahead", "Yes, you can do that"])
def test_a_yes_may_be_more_than_one_word(text):
    assert answer(text) is Answer.YES


@pytest.mark.parametrize("text", ["No.", "nope", "No thanks", "don't", "Yes. No, wait.", "yeah, don't do that",
                                  "cancel", "stop", "I do not want that", "This is not what I asked for"])
def test_any_word_of_refusal_is_a_no(text):
    assert answer(text) is Answer.NO


@pytest.mark.parametrize("text", ["Yes to all", "Yes, to everything.", "Yeah, yes for all of them", "Yes, always"])
def test_yes_to_all(text):
    assert answer(text) is Answer.YES_TO_ALL


@pytest.mark.parametrize("text", ["", "okay", "Sure", "maybe later", "what is this", "I keep telling you yes",
                                  "all of the files have been approved",
                                  "yes I think that one is the file we looked at earlier today"])
def test_anything_else_is_unclear(text):
    assert answer(text) is Answer.UNCLEAR


async def test_an_unclear_answer_is_asked_again_once_and_never_counts_as_no():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("maybe later")
    await ticks()
    assert r.claude.permission_results == []
    assert r.speaker.said == [QUESTION, ASK_AGAIN]
    await r.hear("some talk from the room")
    await ticks()
    assert r.claude.permission_results == []
    assert r.speaker.said == [QUESTION, ASK_AGAIN]             # not repeated for every noise
    await r.turn("Yes, yes.")
    assert r.claude.permission_results == [True]
    assert r.speaker.said[-1] == "Done."


async def test_an_unclear_answer_then_a_no_is_a_no():
    r = Rig(FakeClaude([["Fine."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("what is this")
    await ticks()
    await r.turn("No.")
    assert r.claude.permission_results == [False]


async def test_yes_to_all_covers_the_rest_of_that_reply_only():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."], ["Three."]], permission="edit the file notes.txt", gate=gate))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("Yes to all")
    await ticks()
    assert r.claude.permission_results == [True]
    assert await r.conv.ask_permission("run a command") is True        # same reply: not asked
    assert [s for s in r.speaker.said if s.endswith("Yes or no?")] == [QUESTION]
    gate.set()
    await r.conv.settle()

    await r.hear("and once more")                                       # a new reply asks again
    await ticks()
    assert r.speaker.said[-1] == QUESTION
    await r.turn("No.")
    assert r.claude.permission_results == [True, False]


async def test_the_question_is_asked_afresh_after_an_unclear_answer_to_an_earlier_one():
    r = Rig(FakeClaude([["Done."], ["Again."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("hmm")
    await ticks()
    await r.turn("Yes.")
    await r.hear("and once more")
    await ticks()
    await r.hear("hmm")
    await ticks()
    assert r.speaker.said[-1] == ASK_AGAIN                              # counted per question
    await r.turn("Yes.")
    assert r.claude.permission_results == [True, True]
