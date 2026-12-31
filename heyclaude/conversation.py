"""The rules of the conversation: asleep, listening, thinking, speaking."""
import asyncio
import contextlib
import logging
import time
from typing import Callable

from .config import ACK_DELAY_S, ECHO_GUARD_S, RESUME_WINDOW_S, WORKING_SOUND_DELAY_S
from .phrases import Answer, Intent, answer, classify, find_wake, is_name_only, is_stop_like, is_thanks
from .ports import ClaudePort, SpeakerPort, State, UiPort, Utterance
from .sentences import SentenceBuffer

log = logging.getLogger(__name__)

UNREACHABLE = "I can't reach Claude right now."
# Said once when the answer to a yes/no question was neither.
ASK_AGAIN = "Sorry, was that a yes or a no?"
# Claude ends a reply with this when the user asked it to sleep but the phrase was misheard.
SLEEP_MARKER = "[[sleep]]"
# Said when the answer does not start right away, so the user knows they were heard.
FILLERS = ["One moment.", "Let me think.", "One second.", "Let me check."]


class Conversation:
    def __init__(self, claude: ClaudePort, speaker: SpeakerPort, ui: UiPort,
                 clock: Callable[[], float] = time.monotonic,
                 working_delay: float = WORKING_SOUND_DELAY_S, cancel_timeout: float = 3.0,
                 ack_delay: float = ACK_DELAY_S) -> None:
        self._claude = claude
        self._speaker = speaker
        self._ui = ui
        self._clock = clock
        self._working_delay = working_delay
        self._cancel_timeout = cancel_timeout          # how long to wait for Claude to stop
        self._ack_delay = ack_delay
        self._ack_timer: asyncio.Task | None = None
        self._fillers_said = 0
        # True with a headset: the microphone cannot hear Claude, so nothing the user says is
        # mistaken for an echo and talking over Claude interrupts it.
        self.echo_free = False
        # Diagnostics, off unless switched on in the tray menu: log the text of phrases of up to
        # four words, to see how the wake phrase is being misheard.
        self.log_short_phrases = False
        self._asking = asyncio.Lock()                  # one yes/no question at a time
        self.state = State.ASLEEP
        self._reply: asyncio.Task | None = None        # the reply in progress
        self._answer: asyncio.Future | None = None     # an open yes/no question
        self._unclear = 0                              # answers to it that were neither yes nor no
        self._yes_to_all: asyncio.Task | None = None   # the reply the user said "yes to all" for
        self._slept_at: float | None = None
        self._working_timer: asyncio.Task | None = None
        self._working_on = False
        self._asked_something = False                  # Claude's last reply ended with a question

    # ---- what the microphone heard -------------------------------------------------

    async def handle(self, utt: Utterance) -> None:
        intent, rest = classify(utt.text)
        log.info("heard %d words: %s", len(utt.text.split()), intent.value)     # never the words
        if self.log_short_phrases and len(utt.text.split()) <= 4:
            log.info("diagnostics, short phrase heard: %r", utt.text)           # only when switched on
        # Speech that began while Claude was talking is most likely its own voice.
        echo = not self.echo_free and utt.started < self._speaker.last_audio_end + ECHO_GUARD_S

        if self.state is State.ASLEEP:
            found, rest = find_wake(utt.text)
            if found and not echo:
                await self.wake()
                if rest and classify(rest)[0] is not Intent.SLEEP and not is_thanks(rest):
                    self._start_reply(rest)
            return
        if intent is Intent.SLEEP:
            await self.sleep()
            return
        if intent is Intent.STOP or (self._replying and is_stop_like(utt.text)):
            if self._replying:
                await self._interrupt()
                self._set(State.LISTENING)
            return
        if echo:
            return
        if self._answer is not None:
            if not self._answer.done():
                self._answered(utt.text)
            return
        if self._replying:
            # While Claude works or speaks it does not listen, except for its name.
            found, rest = find_wake(utt.text)
            if not found or not self.echo_free:
                return
            await self._interrupt()
            self._set(State.LISTENING)
            intent = Intent.WAKE
            if classify(rest)[0] is Intent.SLEEP:
                await self.sleep()
                return
        text = rest if intent is Intent.WAKE else utt.text.strip()
        # "OK" or "Thank you" after an answer needs no reply: it just clears the text on screen.
        if is_thanks(text) and not self._asked_something:
            self._ui.clear_text()
            return
        if text and not is_name_only(text):
            self._ui.heard()
            self._start_reply(text)
        elif intent is Intent.WAKE:
            self._ui.chime("wake")              # already awake: confirm that it is listening

    def _answered(self, text: str) -> None:
        """Something was said while a yes/no question is open."""
        self._ui.user_said(text.strip())
        verdict = answer(text)
        log.info("answer to the question: %s", verdict.value)
        if verdict is Answer.UNCLEAR:
            # Neither yes nor no (other talk, a noise): nothing is allowed, and the question stays
            # open. Asked again aloud only once, so a noisy room does not make it repeat forever.
            self._unclear += 1
            if self._unclear == 1:
                self._say(ASK_AGAIN)
            return
        if verdict is Answer.YES_TO_ALL:
            self._yes_to_all = self._reply
        self._answer.set_result(verdict is not Answer.NO)

    # ---- tray menu -----------------------------------------------------------------

    async def wake(self) -> None:
        if self.state is not State.ASLEEP:
            return
        fresh = self._slept_at is None or self._clock() - self._slept_at > RESUME_WINDOW_S
        self._ui.chime("wake")
        self._set(State.LISTENING)
        if fresh:
            await self._bounded(self._claude.reset(), "reset")

    async def sleep(self) -> None:
        if self.state is State.ASLEEP:
            return
        # Asleep at once; telling Claude to stop may take a moment.
        self._fall_asleep()
        await self._interrupt()

    def _fall_asleep(self) -> None:
        self._ui.chime("sleep")
        self._slept_at = self._clock()
        self._set(State.ASLEEP)

    async def speech_started(self) -> None:
        """The user began to speak. With a headset, a yes/no question goes quiet at once so
        they can answer it. Other talk while Claude works is not listened to."""
        if self.echo_free and self.state is not State.ASLEEP and self._answer is not None:
            self._speaker.stop()

    @property
    def waiting_for_user(self) -> bool:
        """True while it is the user's turn to say something longer than a command."""
        return self.state is State.LISTENING

    async def settle(self) -> None:
        """Wait for the reply in progress, if any."""
        if self._reply is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self._reply

    # ---- asked by Claude -----------------------------------------------------------

    async def ask_permission(self, description: str) -> bool:
        """Ask aloud before Claude changes something. Only a clear yes allows it; an answer that
        is neither yes nor no leaves the question open. After "yes to all", the rest of the same
        reply is allowed without asking."""
        reply = self._reply
        async with self._asking:
            # Refuse silently unless the reply that wants this is still the one in progress.
            if self.state is State.ASLEEP or reply is None or reply is not self._reply or reply.done():
                return False
            if self._yes_to_all is reply:
                return True
            self._stop_working()
            self._stop_ack()
            answer = self._answer = asyncio.get_running_loop().create_future()
            self._unclear = 0
            self._say(f"I'd like to {description}. Yes or no?")
            try:
                allowed = await answer
            finally:
                if self._answer is answer:
                    self._answer = None
            if reply is self._reply and not reply.done():
                self._set(State.THINKING)
                self._start_working()
            return allowed

    # ---- internals -----------------------------------------------------------------

    @property
    def _replying(self) -> bool:
        return self._reply is not None and not self._reply.done()

    def _set(self, state: State) -> None:
        if state is not self.state:
            self.state = state
            log.info("state: %s", state.value)
            self._ui.show(state)

    def _say(self, sentence: str) -> None:
        self._asked_something = sentence.rstrip().endswith("?")
        self._set(State.SPEAKING)
        self._ui.claude_said(sentence)
        self._speaker.say(sentence)

    def _start_reply(self, text: str) -> None:
        self._ui.user_said(text)
        self._reply = asyncio.create_task(self._run_reply(text))

    async def _run_reply(self, text: str) -> None:
        self._set(State.THINKING)
        buffer = SentenceBuffer()
        wants_sleep = False

        def speak(sentences: list[str]) -> None:
            nonlocal wants_sleep
            for sentence in sentences:
                if SLEEP_MARKER in sentence:
                    wants_sleep = True
                    sentence = sentence.replace(SLEEP_MARKER, "").strip()
                if any(ch.isalnum() for ch in sentence):
                    self._say(sentence)

        self._start_working()
        self._ack_timer = asyncio.create_task(self._filler_after_delay())
        try:
            async for chunk in self._claude.send(text):
                self._stop_working()
                self._stop_ack()
                speak(buffer.feed(chunk))
                self._start_working()          # in case Claude now goes quiet to do some work
            speak(buffer.flush())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.error("Claude failed: %s: %s", type(exc).__name__, exc)
            self._stop_working()
            self._ui.chime("error")
            self._say(UNREACHABLE)
        finally:
            self._stop_working()
            self._stop_ack()
        await self._speaker.drained()
        if wants_sleep:
            self._fall_asleep()
        else:
            self._set(State.LISTENING)

    async def _interrupt(self) -> None:
        """Stop the reply in progress: Claude's work, the speech, and any open question."""
        reply, self._reply = self._reply, None
        was_replying = reply is not None and not reply.done()
        self._stop_working()
        self._stop_ack()
        if self._answer is not None and not self._answer.done():
            self._answer.set_result(False)
        if reply is not None:
            reply.cancel()                  # first, so nothing more is said while Claude is told
        self._speaker.stop()
        if was_replying and not await self._bounded(self._claude.cancel(), "cancel"):
            await self._bounded(self._claude.reset(), "reset")     # stuck: drop the session
        if reply is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reply

    async def _bounded(self, action, what: str) -> bool:
        """Run a Claude action with a time limit. False if it failed or took too long."""
        try:
            await asyncio.wait_for(action, self._cancel_timeout)
            return True
        except Exception as exc:
            log.error("%s failed: %s", what, type(exc).__name__)
            return False

    async def _filler_after_delay(self) -> None:
        await asyncio.sleep(self._ack_delay)
        if self._answer is None:                # not on top of a yes/no question
            self._speaker.say(FILLERS[self._fillers_said % len(FILLERS)])
            self._fillers_said += 1

    def _stop_ack(self) -> None:
        if self._ack_timer is not None:
            self._ack_timer.cancel()
            self._ack_timer = None

    def _start_working(self) -> None:
        self._stop_working()
        self._working_timer = asyncio.create_task(self._working_after_delay())

    async def _working_after_delay(self) -> None:
        await asyncio.sleep(self._working_delay)
        await self._speaker.drained()          # never over Claude's own voice
        self._working_on = True
        self._set(State.THINKING)
        self._ui.working(True)

    def _stop_working(self) -> None:
        if self._working_timer is not None:
            self._working_timer.cancel()
            self._working_timer = None
        if self._working_on:
            self._working_on = False
            self._ui.working(False)
