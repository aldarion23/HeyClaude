import asyncio
import math

import pytest

from heyclaude.conversation import Conversation
from heyclaude.ports import ClaudeUnavailable, State, Utterance
from tests.fakes import FakeClaude, FakeClock, FakeSpeaker, FakeUi

ASLEEP, LISTENING, THINKING, SPEAKING = State.ASLEEP, State.LISTENING, State.THINKING, State.SPEAKING


class Rig:
    def __init__(self, claude=None, speaker=None, working_delay=0.05, ack_delay=999.0, echo_free=False):
        self.claude = claude or FakeClaude()
        self.speaker = speaker or FakeSpeaker()
        self.ui = FakeUi()
        self.clock = FakeClock()
        self.conv = Conversation(self.claude, self.speaker, self.ui, clock=self.clock,
                                 working_delay=working_delay, ack_delay=ack_delay)
        self.conv.echo_free = echo_free
        self.claude.ask = self.conv.ask_permission

    async def hear(self, text: str, started: float = 0.0) -> None:
        await self.conv.handle(Utterance(text, started, started + 1.0))

    async def turn(self, text: str, started: float = 0.0) -> None:
        await self.hear(text, started)
        await self.conv.settle()


async def ticks(n: int = 30) -> None:
    for _ in range(n):
        await asyncio.sleep(0)


async def test_asleep_ignores_everything_but_wake():
    r = Rig()
    await r.turn("what time is it")
    assert r.claude.sent == []
    assert r.conv.state is ASLEEP
    assert r.ui.chimes == []


async def test_wake_chimes_and_listens():
    r = Rig()
    await r.turn("Hey Claude")
    assert r.conv.state is LISTENING
    assert r.ui.chimes == ["wake"]
    assert r.claude.sent == []
    assert r.claude.resets == 1


async def test_wake_with_remainder_sends_it():
    r = Rig(FakeClaude([["Four."]]))
    await r.turn("Hey Claude, what's two plus two?")
    assert r.claude.sent == ["what's two plus two?"]
    assert r.speaker.said == ["Four."]
    assert r.conv.state is LISTENING


async def test_turns_continue_without_wake_phrase():
    r = Rig()
    await r.turn("Hey Claude")
    for text in ("first question", "second question", "third question"):
        await r.turn(text)
    assert r.claude.sent == ["first question", "second question", "third question"]


async def test_saying_the_wake_phrase_while_awake_sends_only_the_rest():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Hey Claude, what's the time?")
    assert r.claude.sent == ["what's the time?"]
    assert r.ui.chimes == ["wake"]


async def test_saying_only_the_wake_phrase_while_awake_is_acknowledged_with_the_chime():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Hey Claude")
    assert r.claude.sent == []
    assert r.ui.chimes == ["wake", "wake"]
    assert r.conv.state is LISTENING


async def test_sentences_spoken_as_they_arrive():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. Tw", "o. Three"]], gate=gate, gate_after=1))
    await r.hear("Hey Claude, count")
    await ticks()
    assert r.speaker.said == ["One."]
    assert r.conv.state is SPEAKING
    gate.set()
    await r.conv.settle()
    assert r.speaker.said == ["One.", "Two.", "Three"]


async def test_thinking_until_the_first_sentence():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["Hi."]], gate=gate, gate_after=0))
    await r.hear("Hey Claude, hello")
    await ticks()
    assert r.conv.state is THINKING
    gate.set()
    await r.conv.settle()
    assert r.conv.state is LISTENING


async def test_sleep_phrase_never_sent():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Claude, go to sleep")
    assert r.claude.sent == []
    assert r.ui.chimes == ["wake", "sleep"]
    assert r.conv.state is ASLEEP
    assert r.claude.cancelled == 0


async def test_sleep_mid_reply_cancels_and_stops_speech():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate))
    await r.hear("Hey Claude, count")
    await ticks()
    await r.hear("Claude, go to sleep")
    assert r.claude.cancelled == 1
    assert r.speaker.stopped == 1
    assert r.conv.state is ASLEEP
    gate.set()
    await r.conv.settle()
    assert r.speaker.said == ["One."]
    assert r.conv.state is ASLEEP


async def test_stop_mid_reply_keeps_listening():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."], ["Sure."]], gate=gate))
    await r.hear("Hey Claude, count")
    await ticks()
    await r.hear("Claude, stop")
    assert r.claude.cancelled == 1
    assert r.speaker.stopped == 1
    assert r.conv.state is LISTENING
    gate.set()
    await r.turn("next question")
    assert r.claude.sent == ["count", "next question"]


async def test_stop_while_idle_does_nothing():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Claude, stop")
    assert r.claude.sent == [] and r.claude.cancelled == 0
    assert r.conv.state is LISTENING


async def test_speech_while_thinking_is_dropped():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["Hi."]], gate=gate, gate_after=0))
    await r.hear("Hey Claude, hello")
    await ticks()
    await r.hear("and another thing")
    gate.set()
    await r.conv.settle()
    assert r.claude.sent == ["hello"]


async def test_speech_during_playback_is_dropped():
    r = Rig()
    await r.turn("Hey Claude")
    r.speaker.last_audio_end = math.inf
    await r.turn("and another thing", started=50.0)
    assert r.claude.sent == []


async def test_echo_tail_dropped():
    r = Rig()
    await r.turn("Hey Claude")
    r.speaker.last_audio_end = 10.0
    await r.turn("tail of its own voice", started=10.2)
    assert r.claude.sent == []
    await r.turn("a real question", started=10.4)
    assert r.claude.sent == ["a real question"]


async def test_sleep_and_stop_pass_the_echo_guard():
    r = Rig()
    await r.turn("Hey Claude")
    r.speaker.last_audio_end = math.inf
    await r.turn("Claude, go to sleep", started=50.0)
    assert r.conv.state is ASLEEP


@pytest.mark.parametrize("answer, allowed", [
    ("Yes.", True), ("No", False), ("Yes, yes.", True), ("Yeah, go ahead", True), ("Yes, please do that", True),
    ("No, don't", False), ("Yes. No, wait.", False), ("maybe not", False)])
async def test_permission_answer(answer, allowed):
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    assert r.speaker.said == ["I'd like to edit the file notes.txt. Yes or no?"]
    await r.turn(answer)
    assert r.claude.permission_results == [allowed]
    assert r.claude.sent == ["fix my notes"]
    assert r.speaker.said[-1] == "Done."
    assert r.conv.state is LISTENING


async def test_permission_answer_heard_during_the_question_is_ignored():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"), FakeSpeaker(auto_finish=False))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("yes", started=5.0)            # the question is still being spoken
    await ticks()
    assert r.claude.permission_results == []
    r.speaker.finish(at=20.0)
    await r.hear("yes", started=21.0)
    await ticks()
    assert r.claude.permission_results == [True]


async def test_sleep_while_permission_pending():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.hear("Claude, go to sleep")
    await ticks()
    assert r.claude.permission_results == [False]
    assert r.claude.cancelled == 1
    assert r.conv.state is ASLEEP
    assert "Done." not in r.speaker.said


async def test_no_working_sound_for_a_quick_reply():
    r = Rig(FakeClaude([["Hi."]]), working_delay=0.05)
    await r.turn("Hey Claude, hello")
    await asyncio.sleep(0.1)
    assert r.ui.working_calls == []


async def test_working_sound_for_a_slow_reply():
    r = Rig(FakeClaude([["Hi."]], delay=0.15), working_delay=0.05)
    await r.turn("Hey Claude, hello")
    assert r.ui.working_calls == [True, False]


async def test_working_sound_stops_on_sleep():
    r = Rig(FakeClaude([["Hi."]], delay=5.0), working_delay=0.02)
    await r.hear("Hey Claude, hello")
    await asyncio.sleep(0.06)
    await r.hear("Claude, go to sleep")
    assert r.ui.working_calls == [True, False]


async def test_no_working_sound_while_a_permission_question_is_open():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"), working_delay=0.02)
    await r.hear("Hey Claude, fix my notes")
    await asyncio.sleep(0.08)
    assert r.ui.working_calls == []
    await r.turn("yes")


async def test_resume_within_15_minutes_keeps_conversation():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Claude, go to sleep")
    r.clock.advance(899)
    await r.turn("Hey Claude")
    assert r.claude.resets == 1


async def test_waking_after_15_minutes_starts_fresh():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Claude, go to sleep")
    r.clock.advance(901)
    await r.turn("Hey Claude")
    assert r.claude.resets == 2


async def test_claude_unavailable_is_spoken_and_recovers():
    r = Rig(FakeClaude([ClaudeUnavailable("not logged in"), ["Hello again."]]))
    await r.turn("Hey Claude, hello")
    assert r.speaker.said == ["I can't reach Claude right now."]
    assert r.ui.chimes == ["wake", "error"]
    assert r.conv.state is LISTENING
    await r.turn("are you there")
    assert r.speaker.said[-1] == "Hello again."


async def test_an_unexpected_error_mid_reply_is_handled_the_same_way():
    class Broken(FakeClaude):
        async def send(self, text):
            yield "Partly. "
            raise RuntimeError("stream died")
    r = Rig(Broken())
    await r.turn("Hey Claude, hello")
    assert r.speaker.said == ["Partly.", "I can't reach Claude right now."]
    assert r.conv.state is LISTENING


async def test_empty_reply_returns_to_listening():
    r = Rig(FakeClaude([[]]))
    await r.turn("Hey Claude, do nothing")
    assert r.speaker.said == []
    assert r.conv.state is LISTENING


async def test_tray_wake_and_sleep():
    r = Rig()
    await r.conv.wake()
    assert r.conv.state is LISTENING and r.ui.chimes == ["wake"]
    await r.conv.wake()
    assert r.ui.chimes == ["wake"]
    await r.conv.sleep()
    assert r.conv.state is ASLEEP and r.ui.chimes == ["wake", "sleep"]
    await r.conv.sleep()
    assert r.ui.chimes == ["wake", "sleep"]


async def test_every_state_change_is_shown():
    r = Rig(FakeClaude([["Four."]]))
    await r.turn("Hey Claude, what's two plus two?")
    await r.turn("Claude, go to sleep")
    assert r.ui.shown == [LISTENING, THINKING, SPEAKING, LISTENING, ASLEEP]


async def test_nothing_more_is_said_once_stop_was_heard():
    """Telling Claude to stop takes a moment; the reply must not keep talking meanwhile."""
    gate = asyncio.Event()

    class SlowToCancel(FakeClaude):
        async def cancel(self):
            gate.set()                      # more reply text arrives while the cancel is under way
            await ticks()
            await super().cancel()

    r = Rig(SlowToCancel([["One. ", "Two. ", "Three."]], gate=gate))
    await r.hear("Hey Claude, count")
    await ticks()
    await r.hear("Claude, stop")
    assert r.speaker.said == ["One."]
    assert r.conv.state is LISTENING


async def test_just_the_name_is_not_a_message():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Claude.")
    assert r.claude.sent == []


async def test_two_permission_questions_are_asked_one_after_the_other():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["Done."]], gate=gate, gate_after=0))
    await r.hear("Hey Claude, tidy up")
    await ticks()
    first = asyncio.ensure_future(r.conv.ask_permission("edit the file a.txt"))
    second = asyncio.ensure_future(r.conv.ask_permission("edit the file b.txt"))
    await ticks()
    assert r.speaker.said == ["I'd like to edit the file a.txt. Yes or no?"]
    await r.hear("yes")
    await ticks()
    assert first.done() and first.result() is True
    assert r.speaker.said[-1] == "I'd like to edit the file b.txt. Yes or no?"
    assert not second.done()
    await r.hear("no")
    await ticks()
    assert second.result() is False
    gate.set()
    await r.conv.settle()


async def test_a_permission_request_outside_a_reply_is_refused_silently():
    r = Rig()
    await r.turn("Hey Claude")
    assert await r.conv.ask_permission("edit the file a.txt") is False
    assert r.speaker.said == []


async def test_a_second_question_is_refused_after_sleep():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["Done."]], gate=gate, gate_after=0))
    await r.hear("Hey Claude, tidy up")
    await ticks()
    first = asyncio.ensure_future(r.conv.ask_permission("edit the file a.txt"))
    second = asyncio.ensure_future(r.conv.ask_permission("edit the file b.txt"))
    await ticks()
    await r.hear("Claude, go to sleep")
    await ticks()
    assert first.result() is False and second.result() is False
    assert len(r.speaker.said) == 1


async def test_sleep_is_immediate_even_if_claude_is_slow_to_stop():
    gate = asyncio.Event()
    seen = []

    class Hangs(FakeClaude):
        async def cancel(self):
            seen.append((r.conv.state, list(r.ui.chimes)))
            await asyncio.sleep(30)

    r = Rig(Hangs([["One. ", "Two."]], gate=gate))
    r.conv = Conversation(r.claude, r.speaker, r.ui, clock=r.clock, working_delay=0.05, cancel_timeout=0.05)
    await r.hear("Hey Claude, count")
    await ticks()
    await asyncio.wait_for(r.hear("Claude, go to sleep"), 1.0)
    assert seen == [(ASLEEP, ["wake", "sleep"])]      # asleep and chimed before waiting on Claude
    assert r.conv.state is ASLEEP
    assert r.claude.resets == 2                       # the stuck session was dropped


async def test_working_sound_returns_when_claude_goes_quiet_mid_reply():
    class LeadInThenWork(FakeClaude):
        async def send(self, text):
            self.sent.append(text)
            yield "Let me check that.\n"
            await asyncio.sleep(0.2)                  # tools running, nothing to say
            yield "It is done."

    r = Rig(LeadInThenWork(), working_delay=0.05)
    await r.turn("Hey Claude, check something")
    assert r.speaker.said == ["Let me check that.", "It is done."]
    assert r.ui.working_calls == [True, False]


async def test_working_sound_waits_until_speech_has_finished():
    class LeadInThenWork(FakeClaude):
        async def send(self, text):
            self.sent.append(text)
            yield "Let me check that.\n"
            await asyncio.sleep(0.2)
            yield "Done."

    speaker = FakeSpeaker(auto_finish=False)
    r = Rig(LeadInThenWork(), speaker, working_delay=0.05)
    await r.hear("Hey Claude, check something")
    await asyncio.sleep(0.12)
    assert r.ui.working_calls == []                   # still speaking the lead-in
    speaker.finish(at=5.0)
    await asyncio.sleep(0.03)
    assert r.ui.working_calls == [True]
    await asyncio.sleep(0.2)
    speaker.finish(at=6.0)
    await r.conv.settle()
    assert r.ui.working_calls == [True, False]


@pytest.mark.parametrize("heard", ["Pod stop", "Clawed, stop.", "Lord stop"])
async def test_a_misheard_name_before_stop_still_stops_a_reply(heard):
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate))
    await r.hear("Hey Claude, count")
    await ticks()
    await r.hear(heard)
    assert r.claude.cancelled == 1
    assert r.conv.state is LISTENING


async def test_two_words_ending_in_stop_are_a_normal_message_when_nothing_is_playing():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("Bus stop")
    assert r.claude.sent == ["Bus stop"]


@pytest.mark.parametrize("chunks, spoken", [
    (["Good night. [[sleep]]"], ["Good night."]),
    (["Okay, sleeping now. [[sl", "eep]]"], ["Okay, sleeping now."]),
    (["[[sleep]]"], []),
])
async def test_claude_can_put_itself_to_sleep_when_the_phrase_was_misheard(chunks, spoken):
    r = Rig(FakeClaude([chunks]))
    await r.turn("Hey Claude")
    await r.turn("Clodd, go to slip")               # not recognised as the sleep phrase
    assert r.claude.sent == ["Clodd, go to slip"]
    assert r.speaker.said == spoken
    assert r.conv.state is ASLEEP
    assert r.ui.chimes == ["wake", "sleep"]
    await r.turn("what time is it")
    assert r.claude.sent == ["Clodd, go to slip"]   # really asleep
    await r.turn("Hey Claude")
    assert r.conv.state is LISTENING
    assert r.claude.resets == 1                     # same conversation: within 15 minutes


# ---- a quick response so the user knows they were heard ---------------------------------

async def test_every_message_is_acknowledged_at_once_with_a_sound():
    r = Rig()
    await r.turn("Hey Claude")
    assert r.ui.heard_count == 0                    # the wake chime is its own acknowledgement
    await r.turn("first question")
    await r.turn("second question")
    assert r.ui.heard_count == 2


async def test_the_screen_shows_what_was_understood_and_what_claude_says():
    r = Rig(FakeClaude([["Four. ", "Really."], ["Forty."]]))
    await r.turn("Hey Claude, what's two plus two?")
    assert r.ui.user_texts == ["what's two plus two?"]
    assert r.ui.claude_texts == ["Four.", "Really."]
    await r.turn("times ten")
    assert r.ui.user_texts == ["what's two plus two?", "times ten"]
    assert r.ui.claude_texts == ["Four.", "Really.", "Forty."]


async def test_the_screen_shows_the_yes_or_no_question_and_the_answer_it_understood():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"))
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    assert r.ui.claude_texts == ["I'd like to edit the file notes.txt. Yes or no?"]
    await r.turn("Yes.")
    assert r.ui.user_texts == ["fix my notes", "Yes."]
    assert r.ui.claude_texts[-1] == "Done."


async def test_the_sleep_marker_is_never_shown_on_screen():
    r = Rig(FakeClaude([["Good night. [[sleep]]"]]))
    await r.turn("Hey Claude")
    await r.turn("Clodd, go to slip")
    assert r.ui.claude_texts == ["Good night."]


async def test_a_spoken_filler_when_the_answer_is_not_immediate():
    r = Rig(FakeClaude([["Hi."], ["Sure."]], delay=0.15), ack_delay=0.05, working_delay=999)
    await r.turn("Hey Claude, hello")
    assert r.speaker.said == ["One moment.", "Hi."]
    await r.turn("and again")
    assert r.speaker.said == ["One moment.", "Hi.", "Let me think.", "Sure."]


async def test_no_filler_when_the_answer_is_quick():
    r = Rig(FakeClaude([["Hi."]]), ack_delay=0.05)
    await r.turn("Hey Claude, hello")
    await asyncio.sleep(0.1)
    assert r.speaker.said == ["Hi."]


async def test_no_filler_after_stop():
    r = Rig(FakeClaude([["Hi."]], delay=5.0), ack_delay=0.05)
    await r.hear("Hey Claude, hello")
    await asyncio.sleep(0.02)
    await r.hear("Claude, stop")
    await asyncio.sleep(0.1)
    assert r.speaker.said == []


# ---- headset mode: no echo, so the user can talk over Claude ----------------------------

async def test_headset_speech_that_overlaps_the_end_of_an_answer_is_not_thrown_away():
    r = Rig(echo_free=True)
    await r.turn("Hey Claude")
    r.speaker.last_audio_end = 10.0
    await r.turn("a question started while Claude was finishing", started=9.0)
    assert r.claude.sent == ["a question started while Claude was finishing"]


async def test_headset_other_talk_while_claude_works_is_ignored():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate), echo_free=True)
    await r.hear("Hey Claude, count")
    await ticks()
    await r.hear("no wait, tell me a joke instead")
    assert r.claude.cancelled == 0 and r.speaker.stopped == 0
    gate.set()
    await r.conv.settle()
    assert r.claude.sent == ["count"] and r.speaker.said == ["One.", "Two."]
    assert r.conv.state is LISTENING


async def test_headset_hey_claude_while_it_works_interrupts_and_becomes_the_new_message():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."], ["Okay."]], gate=gate), echo_free=True)
    await r.hear("Hey Claude, count")
    await ticks()
    r.claude.gate = None                            # the next reply is not held open
    await r.turn("Hey Claude, tell me a joke instead")
    assert r.claude.cancelled == 1
    assert r.speaker.stopped >= 1
    assert r.claude.sent == ["count", "tell me a joke instead"]
    assert r.speaker.said == ["One.", "Okay."]
    assert r.conv.state is LISTENING


async def test_headset_just_hey_claude_while_it_works_stops_it_and_listens():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate), echo_free=True)
    await r.hear("Hey Claude, count")
    await ticks()
    await r.turn("Hey Claude")
    assert r.claude.cancelled == 1 and r.claude.sent == ["count"]
    assert r.ui.chimes[-1] == "wake" and r.conv.state is LISTENING


async def test_a_long_pause_is_allowed_only_while_waiting_for_the_users_turn():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One."]], gate=gate, gate_after=0), echo_free=True)
    assert not r.conv.waiting_for_user              # asleep: react quickly to the wake phrase
    await r.turn("Hey Claude")
    assert r.conv.waiting_for_user
    await r.hear("count")
    await ticks()
    assert not r.conv.waiting_for_user              # working: react quickly to "Hey Claude" or "stop"
    gate.set()
    await r.conv.settle()
    assert r.conv.waiting_for_user


async def test_headset_stop_just_stops():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate), echo_free=True)
    await r.hear("Hey Claude, count")
    await ticks()
    await r.turn("Stop.")
    assert r.claude.cancelled == 1 and r.claude.sent == ["count"]
    assert r.conv.state is LISTENING


async def test_headset_starting_to_talk_while_claude_works_does_not_interrupt():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate), echo_free=True)
    await r.hear("Hey Claude, count")
    await ticks()
    await r.conv.speech_started()
    assert r.speaker.stopped == 0 and r.claude.cancelled == 0
    gate.set()
    await r.conv.settle()


async def test_headset_starting_to_answer_a_permission_question_only_silences_it():
    r = Rig(FakeClaude([["Done."]], permission="edit the file notes.txt"), echo_free=True)
    await r.hear("Hey Claude, fix my notes")
    await ticks()
    await r.conv.speech_started()
    assert r.claude.cancelled == 0
    await r.turn("Yes.")
    assert r.claude.permission_results == [True]
    assert r.speaker.said[-1] == "Done."


async def test_without_a_headset_starting_to_talk_does_not_interrupt():
    gate = asyncio.Event()
    r = Rig(FakeClaude([["One. ", "Two."]], gate=gate))
    await r.hear("Hey Claude, count")
    await ticks()
    await r.conv.speech_started()
    assert r.speaker.stopped == 0 and r.claude.cancelled == 0
    gate.set()
    await r.conv.settle()


async def test_wake_phrase_at_the_end_of_other_talk_wakes():
    r = Rig()
    await r.turn("yeah okay bye. Hey Claude")
    assert r.conv.state is LISTENING and r.claude.sent == []


async def test_just_the_name_wakes_when_the_greeting_was_clipped():
    r = Rig()
    await r.turn("Claude.")
    assert r.conv.state is LISTENING and r.claude.sent == []


async def test_awake_the_wake_phrase_inside_a_sentence_is_just_part_of_the_message():
    r = Rig()
    await r.turn("Hey Claude")
    await r.turn("write a note saying hey Claude is working")
    assert r.claude.sent == ["write a note saying hey Claude is working"]



# ---- "OK" / "Thank you" clears the text on screen ---------------------------------------

@pytest.mark.parametrize("heard", ["OK.", "Okay", "Thank you.", "Thanks!", "Thank you, Claude.", "OK, thanks", "Okay, thank you"])
async def test_ok_or_thank_you_after_an_answer_clears_the_screen_and_is_not_sent(heard):
    r = Rig()
    await r.turn("Hey Claude, hello")
    await r.turn(heard, started=100.0)
    assert r.claude.sent == ["hello"]
    assert r.ui.cleared == 1 and r.conv.state is LISTENING


async def test_ok_is_an_answer_when_claude_just_asked_something():
    r = Rig(FakeClaude([["Shall I go on?"], ["Fine."]]))
    await r.turn("Hey Claude, hello")
    await r.turn("OK", started=100.0)
    assert r.claude.sent == ["hello", "OK"] and r.ui.cleared == 0


async def test_thanks_inside_a_longer_sentence_is_a_normal_message():
    r = Rig()
    await r.turn("Hey Claude, hello")
    await r.turn("OK so what about tomorrow", started=100.0)
    assert r.claude.sent == ["hello", "OK so what about tomorrow"] and r.ui.cleared == 0


async def test_hey_claude_thank_you_while_asleep_just_wakes():
    r = Rig()
    await r.turn("Hey Claude, thank you")
    assert r.conv.state is LISTENING and r.claude.sent == []
