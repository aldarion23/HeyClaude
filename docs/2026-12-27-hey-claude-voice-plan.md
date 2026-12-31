# Hey Claude Voice Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows tray program that wakes on "Hey Claude", holds a spoken conversation with the locally installed Claude Code, and sleeps on "Claude, go to sleep".

**Architecture:** One asyncio Python process. A mic thread cuts audio into utterances (Silero VAD); each is transcribed locally (faster-whisper on the GPU) and handed to a pure state machine (`conversation`) that talks to three ports: Claude (Claude Agent SDK), a speaker (Piper TTS), and the UI (tray icon + chimes). All rules live in `phrases`, `sentences` and `conversation`, tested with fakes; hardware wrappers are thin.

**Tech Stack:** Python (3.14 if every package installs, else 3.13 — see Task 1), sounddevice, silero-vad, faster-whisper, piper-tts, claude-agent-sdk, pystray + Pillow, numpy, pytest + pytest-asyncio.

**Spec:** `C:\Users\you\HeyClaude\docs\2026-12-27-hey-claude-voice-design.md`

## Global Constraints

- Project root: `C:\Users\you\HeyClaude`; package `heyclaude/`; tests `tests/`; venv `.venv/`. `git init` here; one commit per task.
- Audio never leaves the PC. No audio or transcript is written to disk by this program. No raw transcripts in logs (log states and errors only).
- While ASLEEP, an utterance is only checked for the wake phrase, then dropped.
- No automatic time-out while awake.
- Claude works from `C:\Users\you` using the existing Claude Code login; no API key.
- Free tools: `Read`, `Glob`, `Grep`, `WebSearch`, `WebFetch`. Every other tool needs a spoken yes; anything but a clear yes is no.
- Languages: English and German only. Wake/sleep/stop phrases are English.
- All tunables live in `heyclaude/config.py` with these values: `PAUSE_S = 0.8`, `WORKING_SOUND_DELAY_S = 2.0`, `RESUME_WINDOW_S = 900`, `ECHO_GUARD_S = 0.3`, `SAMPLE_RATE = 16000`, `WHISPER_MODEL = "large-v3-turbo"`, `VOICES = {"en": "en_US-lessac-medium", "de": "de_DE-thorsten-medium"}`, `CWD = Path.home()`.
- One clock everywhere: `time.monotonic()`.
- Before using any claude-agent-sdk call, check its signature in the installed package (the `claude-api` skill has the reference); the names in Task 7 are the expected ones.

## Review Focus

1. **Echo tail:** an utterance that started while Claude was speaking (or within 0.3 s after) but finished afterwards must be dropped, not sent to Claude. → Task 4.
2. **Whisper inventing words from noise** ("Thank you.", "Thanks for watching.", "Untertitel…", empty text) while awake must not become a message to Claude. → Task 5.
3. **"Go to sleep" while a yes/no question is pending** must count as no, cancel the work, and sleep. → Task 4.
4. **Claude unreachable** (not logged in, CLI missing, no network): say "I can't reach Claude right now.", play the error chime, stay awake and listening, don't crash. → Task 4 (rule) and Task 7 (raising).
5. **No microphone, or it disappears mid-run:** tray shows an error state, retries every 5 s, never crashes. → Task 5.

---

### Task 1: Scaffold and prove every dependency works on this machine

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `heyclaude/__init__.py`, `heyclaude/config.py`, `scripts/smoke.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `heyclaude.config` constants exactly as listed in Global Constraints.

- [ ] **Step 1:** `git init`; create `.venv` with `py -3.14 -m venv .venv`; `pip install sounddevice silero-vad faster-whisper piper-tts claude-agent-sdk pystray pillow numpy pytest pytest-asyncio`.
  If any package has no 3.14 build: `pip install uv` (system Python), `uv venv --python 3.13 .venv`, reinstall. Record the Python version used in `pyproject.toml` `requires-python`.
- [ ] **Step 2:** Write `tests/test_config.py` asserting the eight config values above; run `pytest` → FAIL; write `config.py`; run → PASS.
- [ ] **Step 3:** Write `scripts/smoke.py` with four subcommands, each printing `OK <detail>` or raising:
  - `mic` — record 3 s from the default input at 16 kHz, print peak level.
  - `stt` — load `WHISPER_MODEL` with `device="cuda", compute_type="float16"`, transcribe the 3 s recording, print text and seconds taken. If CUDA libraries are missing, install `nvidia-cublas-cu12 nvidia-cudnn-cu12` and add their `bin` dirs to the DLL search path in `heyclaude/__init__.py`.
  - `tts` — download both `VOICES` into `%LOCALAPPDATA%\HeyClaude\voices`, speak "Hello, this is Claude." and "Hallo, hier ist Claude."
  - `claude` — one Agent SDK query "Say the word ready." with `cwd=CWD`, print the reply.
- [ ] **Step 4:** Run all four. Expected: four `OK` lines; `stt` under 1 s for 3 s of audio. `mic` and `tts` need the user at the PC — ask him to say a sentence and confirm he heard both voices.
- [ ] **Step 5:** Commit "scaffold and dependency smoke tests".

### Task 2: `phrases` — recognise wake / sleep / stop / yes / no

**Files:**
- Create: `heyclaude/phrases.py`, `tests/test_phrases.py`

**Interfaces:**
- Produces:
  ```python
  class Intent(Enum): WAKE; SLEEP; STOP; YES; NO; NONE
  def classify(text: str) -> tuple[Intent, str]   # (intent, remainder)
  ```
  Remainder is the original-case text after the wake phrase for WAKE, `""` for SLEEP/STOP/YES/NO, the full text for NONE.

- [ ] **Step 1: Failing tests** (parametrised), `classify(text) == expected`:

  | text | expected |
  |---|---|
  | `"Hey Claude"` | `(WAKE, "")` |
  | `"Hey, Claude. What's the weather?"` | `(WAKE, "What's the weather?")` |
  | `"hey cloud"`, `"Hey Claud!"`, `"Hey Clod"`, `"Hi Claude"`, `"Hey Klaud"`, `"Hey Clawed"` | `(WAKE, "")` |
  | `"I told him hey Claude is a tool"` | `(NONE, <same text>)` |
  | `"Hey Clara"`, `"Hey, close the door"` | `(NONE, …)` |
  | `"Claude, go to sleep."`, `"cloud go to sleep"`, `"Okay Claude, go to sleep now"`, `"Hey Claude, go to sleep"` | `(SLEEP, "")` |
  | `"I should go to sleep early"` | `(NONE, …)` |
  | `"Claude, stop."`, `"Claude stop"`, `"cloud, stop!"` | `(STOP, "")` |
  | `"Claude, stop the server on port 80"` | `(NONE, …)` |
  | `"Yes."`, `"yeah"`, `"yep"`, `"Yes please"`, `"do it"`, `"go ahead"`, `"Ja"`, `"ja bitte"` | `(YES, "")` |
  | `"No."`, `"nope"`, `"nein"`, `"no thanks"`, `"don't"` | `(NO, "")` |
  | `"yes but only the first file"`, `"no idea what you mean"` | `(NONE, …)` |
  | `""`, `"   "` | `(NONE, "")` |

- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Normalise (lowercase, strip punctuation, collapse spaces) for matching only. Name variants: `claude claud cloud clod klaud clawed claude's`. WAKE = optional filler-free start `hey|hi|hay|ok|okay` + name. SLEEP = (optional `hey|ok|okay`) + name + `go to sleep` at the start, at most 2 trailing words. STOP = name + `stop` as the whole utterance. YES/NO = whole-utterance match against the fixed lists in the table. Check order: SLEEP, STOP, WAKE, YES, NO.
- [ ] **Step 4:** Run → PASS. **Step 5:** Commit "phrases".

### Task 3: `sentences` — turn streamed reply text into speakable sentences

**Files:**
- Create: `heyclaude/sentences.py`, `tests/test_sentences.py`

**Interfaces:**
- Produces:
  ```python
  class SentenceBuffer:
      def feed(self, chunk: str) -> list[str]   # complete sentences so far
      def flush(self) -> list[str]              # whatever is left
  ```

- [ ] **Step 1: Failing tests:**
  - feeding `"Hello the"`, `"re. How are"`, `" you? Fine"` returns `[]`, `["Hello there."]`, `["How are you?"]`; `flush()` → `["Fine"]`.
  - `"It costs 3.50 euros. Okay."` → `["It costs 3.50 euros.", "Okay."]` (no split inside a number).
  - `"See e.g. the docs, z.B. hier. Done."` → 2 sentences (no split after `e.g.`, `z.B.`, `Dr.`, `Mr.`, `etc.` mid-sentence).
  - Markdown removed: `"**Bold** and `code` and [link](http://x.y) here."` → `["Bold and code and link here."]`; leading `#`, `-`, `*`, `1.` list markers dropped; a newline ends a sentence.
  - A fenced code block is replaced by the single sentence `"There's a code block I'll skip."` (German reply detection is not needed; English is fine).
  - Whitespace-only and empty pieces are never returned.
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS → **Step 5:** Commit "sentences".

### Task 4: `conversation` — the state machine

**Files:**
- Create: `heyclaude/ports.py`, `heyclaude/conversation.py`, `tests/fakes.py`, `tests/test_conversation.py`

**Interfaces:**
- Consumes: `phrases.classify`, `sentences.SentenceBuffer`, `config`.
- Produces (`ports.py`):
  ```python
  class State(Enum): ASLEEP; LISTENING; THINKING; SPEAKING; ERROR

  @dataclass(frozen=True)
  class Utterance: text: str; lang: str; started: float; ended: float   # lang "en"|"de"

  class ClaudeUnavailable(Exception): ...

  class ClaudePort(Protocol):
      def send(self, text: str) -> AsyncIterator[str]: ...   # reply text chunks; raises ClaudeUnavailable
      async def cancel(self) -> None: ...                    # stop the reply in progress
      async def reset(self) -> None: ...                     # start a fresh conversation

  class SpeakerPort(Protocol):
      def say(self, sentence: str, lang: str) -> None: ...   # queue, returns at once
      def stop(self) -> None: ...                            # drop queue, cut audio now
      async def drained(self) -> None: ...                   # resolves when queue has finished playing
      @property
      def last_audio_end(self) -> float: ...                 # monotonic time playback ended; math.inf while playing; -inf if never

  Chime = Literal["wake", "sleep", "error"]
  class UiPort(Protocol):
      def show(self, state: State) -> None: ...
      def chime(self, name: Chime) -> None: ...
      def working(self, on: bool) -> None: ...               # start/stop the looping "working" sound
  ```
- Produces (`conversation.py`):
  ```python
  class Conversation:
      def __init__(self, claude: ClaudePort, speaker: SpeakerPort, ui: UiPort,
                   clock: Callable[[], float] = time.monotonic): ...
      state: State
      async def handle(self, utt: Utterance) -> None    # returns promptly; the reply runs as a background task
      async def ask_permission(self, description: str) -> bool   # called by claude_link from inside a reply
      async def wake(self) -> None                       # tray menu
      async def sleep(self) -> None                      # tray menu
      async def settle(self) -> None                     # await the background reply task (tests, shutdown)
  ```
- `tests/fakes.py`: `FakeClaude(replies: list[list[str] | Exception])` recording `sent`, `cancelled`, `resets`, with an optional `gate: asyncio.Event` to hold a reply open and an optional `permission: str` it asks via a callback before replying; `FakeSpeaker` recording `said`, `stopped`, with settable `last_audio_end` and manual `finish()`; `FakeUi` recording calls; `FakeClock` with `advance(s)`.

**Rules to implement:**
1. Echo guard first: if `utt.started < speaker.last_audio_end + ECHO_GUARD_S`, only SLEEP and STOP are acted on; everything else is dropped.
2. ASLEEP: only WAKE acts. On wake: if slept longer than `RESUME_WINDOW_S` (or first wake) call `claude.reset()`; chime `wake`; state LISTENING; a non-empty remainder is handled as the first message.
3. LISTENING: SLEEP → sleep. STOP → nothing. Otherwise send the full text (WAKE said again while awake: send the remainder if non-empty, else nothing).
4. Sending: state THINKING; call `ui.working(True)` if no chunk has arrived after `WORKING_SOUND_DELAY_S`, `ui.working(False)` at the first chunk or on end; feed chunks through `SentenceBuffer`; first sentence → state SPEAKING; each sentence → `speaker.say(sentence, utt.lang)`; at end flush, `await speaker.drained()`, state LISTENING. A reply with no text goes straight back to LISTENING.
5. THINKING/SPEAKING: SLEEP → sleep; STOP → `claude.cancel()`, `speaker.stop()`, state LISTENING; anything else dropped — unless a permission question is pending.
6. `ask_permission(description)`: say `f"I'd like to {description}. Yes or no?"`, wait for the next utterance that passes the echo guard: YES → True; anything else → False. SLEEP while pending → False, then sleep.
7. Sleep (from any awake state): `claude.cancel()` if a reply is running, `speaker.stop()`, `ui.working(False)`, chime `sleep`, state ASLEEP, remember the time.
8. `ClaudeUnavailable` or any exception from `send`: chime `error`, say `"I can't reach Claude right now."`, state LISTENING.
9. Every state change calls `ui.show(state)`.

- [ ] **Step 1: Failing tests** (pytest-asyncio; each builds a `Conversation` with fakes; `u(text, started=…)` makes an `Utterance`):
  - `test_asleep_ignores_everything_but_wake`: handle "what time is it" → `claude.sent == []`, state ASLEEP.
  - `test_wake_chimes_and_listens`: "Hey Claude" → state LISTENING, `ui.chimes == ["wake"]`, `claude.sent == []`, `claude.resets == 1`.
  - `test_wake_with_remainder_sends_it`: "Hey Claude, what's two plus two?" with reply `["Four."]` → `claude.sent == ["what's two plus two?"]`, `speaker.said == [("Four.", "en")]`, final state LISTENING.
  - `test_turns_continue_without_wake_phrase`: after wake, three plain utterances → three sends.
  - `test_german_utterance_uses_german_voice`: `lang="de"` → said with `"de"`.
  - `test_sentences_spoken_as_they_arrive`: reply chunks `["One. Tw", "o. Three"]`, gate held after first chunk → `speaker.said` already has "One." before the gate opens; finally `["One.", "Two.", "Three"]`.
  - `test_sleep_phrase_never_sent`: awake, "Claude, go to sleep" → `sent` unchanged, chime `sleep`, state ASLEEP.
  - `test_sleep_mid_reply_cancels_and_stops_speech`: reply gated open, then sleep → `claude.cancelled == 1`, `speaker.stopped == 1`, state ASLEEP.
  - `test_stop_mid_reply_keeps_listening`: "Claude, stop" during SPEAKING → cancelled, stopped, state LISTENING.
  - `test_speech_during_playback_is_dropped`: `speaker.last_audio_end = inf`, utterance "and another thing" → not sent.
  - `test_echo_tail_dropped` (Review Focus 1): playback ended at t=10.0; utterance `started=10.2` dropped; `started=10.4` sent.
  - `test_sleep_and_stop_pass_the_echo_guard`: with `last_audio_end = inf`, SLEEP still sleeps.
  - `test_permission_yes` / `test_permission_no` / `test_permission_unclear_is_no`: FakeClaude asks "edit the file notes.txt"; speaker said `"I'd like to edit the file notes.txt. Yes or no?"`; answers "Yes." → True, "No" → False, "maybe later" → False; none of the answers appear in `claude.sent`.
  - `test_sleep_while_permission_pending` (Review Focus 3): → permission False, cancelled, state ASLEEP.
  - `test_working_sound_only_for_slow_replies`: first chunk after 0.5 s → `ui.working` never True; after 2.5 s → `[True, False]` (drive with FakeClock / patched sleep).
  - `test_resume_within_15_minutes_keeps_conversation`: wake, sleep, advance 899 s, wake → `resets == 1`; advance 901 s instead → `resets == 2`.
  - `test_claude_unavailable_is_spoken_and_recovers` (Review Focus 4): reply is `ClaudeUnavailable()` → said "I can't reach Claude right now.", chime `error`, state LISTENING, next utterance is sent normally.
  - `test_empty_reply_returns_to_listening`.
  - `test_tray_wake_and_sleep` call `wake()` / `sleep()` directly.
  - `test_every_state_change_is_shown`: `ui.shown` equals the sequence of states passed through in a wake → turn → sleep run.
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement the rules. **Step 4:** Run → PASS. **Step 5:** Commit "conversation state machine".

### Task 5: `audio_in` and `transcriber` — microphone to `Utterance`

**Files:**
- Create: `heyclaude/audio_in.py`, `heyclaude/transcriber.py`, `tests/test_segmenter.py`, `tests/test_transcript_filter.py`

**Interfaces:**
- Consumes: `ports.Utterance`, `config`.
- Produces:
  ```python
  # audio_in.py
  @dataclass
  class Clip: samples: np.ndarray; started: float; ended: float   # float32 mono 16 kHz
  class Segmenter:                                   # pure: no device, no model
      def __init__(self, pause_s: float = PAUSE_S, min_speech_s: float = 0.25, max_s: float = 30.0)
      def push(self, frame: np.ndarray, is_speech: bool, t: float) -> Clip | None
  class Microphone:
      def __init__(self, on_clip: Callable[[Clip], None], on_error: Callable[[bool], None])
      def start(self) -> None; def stop(self) -> None
      muted: bool                                    # tray "Mute microphone"
  # transcriber.py
  def clean(text: str, no_speech_prob: float, avg_logprob: float) -> str   # "" means discard
  def pick_lang(probs: dict[str, float]) -> str      # "en" or "de"
  class Transcriber:
      def __init__(self): ...                        # loads WHISPER_MODEL on cuda
      def transcribe(self, clip: Clip) -> Utterance | None
  ```

- [ ] **Step 1: Failing tests:**
  - Segmenter: 1 s speech + 0.8 s silence → one `Clip` whose `started`/`ended` match the speech frames' times (ended = last speech frame); 0.1 s speech blip → `None`; 0.5 s gap inside speech does not split; 31 s of continuous speech is cut at 30 s; includes 0.2 s of pre-roll before the first speech frame.
  - `clean` (Review Focus 2): returns `""` for `"Thank you."`, `"Thanks for watching!"`, `"you"`, `"."`, `"Untertitel der Amara.org-Community"`, `"Vielen Dank."` when `no_speech_prob > 0.5`; returns `""` for any text when `no_speech_prob > 0.8` or `avg_logprob < -1.2`; returns stripped text otherwise; `"Thank you."` with `no_speech_prob = 0.05` is kept.
  - `pick_lang({"en": .2, "de": .7, "nl": .1}) == "de"`; `{"fr": .9, "en": .06, "de": .04}` → `"en"`.
- [ ] **Step 2:** FAIL → **Step 3:** implement. `Microphone`: sounddevice `InputStream` at 16 kHz, 32 ms frames, Silero VAD per frame (threshold 0.5), `Segmenter`, callback from its own thread; when `muted`, frames are dropped. On a device error or no input device: `on_error(True)`, retry opening every 5 s, `on_error(False)` when it works again (Review Focus 5). `Transcriber.transcribe`: detect language on the clip, `pick_lang`, transcribe with that language, `beam_size=1`, `condition_on_previous_text=False`, pass through `clean`, return `None` for `""`.
- [ ] **Step 4:** Run → PASS; then manual: `python -m heyclaude.audio_in` prints one line per utterance (`lang`, seconds, text) — the user speaks English and German sentences and unplugs/replugs the mic once. Expected: correct text within ~0.5 s of the pause; "mic lost" then "mic back", no crash.
- [ ] **Step 5:** Commit "microphone and transcription".

### Task 6: `speaker` and `sounds`

**Files:**
- Create: `heyclaude/speaker.py`, `heyclaude/sounds.py`, `tests/test_sounds.py`, `tests/test_speaker_queue.py`

**Interfaces:**
- Produces: `class PiperSpeaker` implementing `SpeakerPort` (constructor takes `synth: Callable[[str, str], tuple[np.ndarray, int]] | None = None` and `play`/`halt` callables so the queue logic is testable without audio); `sounds.tone(name: Literal["wake","sleep","error","working"]) -> np.ndarray` (float32, 22050 Hz).

- [ ] **Step 1: Failing tests:**
  - `tone`: wake is two rising notes (first dominant frequency < second), sleep two falling, each ≤ 0.4 s, peak ≤ 0.3, starts and ends within 0.01 of zero (no clicks); working ≤ 0.15 s, peak ≤ 0.1.
  - Speaker queue with fake synth/play: `say` ×3 plays in order; `last_audio_end` is `inf` from the first `say` until the last clip finishes, then equals the clock time it finished; `stop()` during clip 1 → clips 2–3 never played, `last_audio_end` finite, `drained()` resolves; `drained()` on an idle speaker resolves at once; a synth exception on one sentence skips it and continues.
- [ ] **Step 2:** FAIL → **Step 3:** implement: one worker thread; synth sentence N+1 while N plays; both Piper voices loaded once at start from `%LOCALAPPDATA%\HeyClaude\voices`; playback via sounddevice `OutputStream`, `stop()` aborts the stream.
- [ ] **Step 4:** PASS; manual: `python -m heyclaude.speaker "First sentence. Second sentence."` speaks with no audible gap over ~0.3 s.
- [ ] **Step 5:** Commit "speaker and sounds".

### Task 7: `claude_link` — the Claude Code connection

**Files:**
- Create: `heyclaude/claude_link.py`, `tests/test_describe_tool.py`

**Interfaces:**
- Consumes: `ports.ClaudePort`, `ports.ClaudeUnavailable`, `config.CWD`.
- Produces:
  ```python
  FREE_TOOLS = ["Read", "Glob", "Grep", "WebSearch", "WebFetch"]
  VOICE_PROMPT: str
  def describe_tool(name: str, tool_input: dict) -> str
  class ClaudeLink:                      # implements ClaudePort
      def __init__(self, ask_permission: Callable[[str], Awaitable[bool]]): ...
  ```
- `VOICE_PROMPT` (exact): "You are in a spoken voice conversation. The user hears your reply through text-to-speech and cannot see anything. Answer in the language the user speaks. Keep replies short and conversational, usually one to three sentences. Never use markdown, lists, headings, code, or emoji. Don't read out code, file contents, or long paths; describe them briefly instead. Speech recognition may mishear words; if a request is unclear, ask. If the user declines a permission request, don't retry it."

- [ ] **Step 1: Failing tests** for `describe_tool`:
  - `("Edit", {"file_path": r"C:\Users\you\notes.txt", …})` → `"edit the file notes.txt"`; `Write` → `"write the file notes.txt"`.
  - `("Bash", {"command": "git status"})` → `"run the command git status"`; a 300-character command → `"run a long command starting with "` + its first 60 characters.
  - `("PowerShell", {"command": "Get-Date"})` → `"run the command Get-Date"`.
  - `("mcp__gmail__send_message", {})` → `"use the tool gmail send message"`.
  - Unknown `("Foo", {})` → `"use the tool Foo"`.
- [ ] **Step 2:** FAIL → **Step 3:** implement `describe_tool`, then `ClaudeLink` on `ClaudeSDKClient` with `ClaudeAgentOptions(cwd=CWD, allowed_tools=FREE_TOOLS, system_prompt=<Claude Code preset with VOICE_PROMPT appended>, can_use_tool=…, include_partial_messages=True)`:
  - `send`: connect lazily; `query(text)`; yield text deltas from the response stream until the result message.
  - `can_use_tool`: `await ask_permission(describe_tool(name, input))` → allow, or deny with message "The user said no."
  - `cancel`: `client.interrupt()` if a reply is running. `reset`: disconnect and drop the client so the next `send` starts a new session.
  - Any connection/CLI/process error → raise `ClaudeUnavailable` and drop the client (Review Focus 4).
- [ ] **Step 4:** PASS; manual: `python -m heyclaude.claude_link` is a typed REPL using a `y/n` console prompt for permission. Check: "What files are on my desktop?" answers without asking; "Create a file called voice-test.txt on my desktop" asks first, `n` → not created, repeat with `y` → created (then delete it); a second question remembers the first; replies contain no markdown.
- [ ] **Step 5:** Commit "claude link".

### Task 8: Tray, wiring, autostart, end-to-end check

**Files:**
- Create: `heyclaude/tray.py`, `heyclaude/app.py`, `heyclaude/__main__.py`, `heyclaude/autostart.py`, `tests/test_autostart.py`, `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: `class Tray` implementing `UiPort` (`__init__(on_wake, on_sleep, on_mute: Callable[[bool], None], on_quit)`); `autostart.enable() / disable() / is_enabled()` managing `HeyClaude.lnk` in the user Startup folder, pointing at `.venv\Scripts\pythonw.exe -m heyclaude` with working directory = project root; `app.main()`.

- [ ] **Step 1: Failing tests** for `autostart` with the Startup folder patched to `tmp_path`: `enable()` creates `HeyClaude.lnk`; `is_enabled()` True; `disable()` removes it; `disable()` twice does not raise.
- [ ] **Step 2:** FAIL → **Step 3:** implement:
  - `Tray`: pystray icon, a filled circle drawn with Pillow — grey `#808080` ASLEEP, green `#2e9e4f` LISTENING, amber `#e0a020` THINKING/SPEAKING, red `#c0392b` ERROR; tooltip "Hey Claude — asleep/listening/thinking/speaking/microphone problem". Menu: Wake, Sleep, Mute microphone (check), Start with Windows (check), Quit. `chime`/`working` play `sounds.tone` on a separate output stream (working loops every 1.2 s until turned off).
  - `app.main()`: asyncio loop on the main thread, pystray in its own thread; `Microphone.on_clip` → transcribe in a single-worker executor → `loop.call_soon_threadsafe` → `Conversation.handle`. Utterances are handled strictly in order. `on_error(True)` → `ui.show(State.ERROR)`; `on_error(False)` → show the conversation's current state. First run enables autostart. A single-instance lock (named mutex `HeyClaudeVoice`) makes a second launch exit silently. Quit: sleep, stop mic, `await conversation.settle()`, exit.
  - Logging to `%LOCALAPPDATA%\HeyClaude\heyclaude.log`: state changes and errors only, never transcripts.
  - `README.md`: what it does, the phrases, the tray menu, how to start/stop, where the log is.
- [ ] **Step 4:** `pytest` → all PASS. Then the end-to-end run-through with the user (`.venv\Scripts\pythonw.exe -m heyclaude`):
  1. Icon grey. Talk normally for 20 s → nothing happens.
  2. "Hey Claude" → rising chime, green.
  3. Three questions in a row, one in German → three spoken answers, German answered in German.
  4. Ask something long ("tell me about the history of Rome"), say "Claude, stop" mid-answer → it stops, stays green.
  5. "Create a file called voice-test.txt on my desktop" → asked yes/no; say "no" → no file. Ask again, say "yes" → file exists.
  6. During a long answer say "Claude, go to sleep" → cuts off, falling chime, grey.
  7. "Hey Claude, what did I just ask you to create?" → remembers (within 15 minutes).
  8. Stay silent with speakers on while it gives a long answer → it never answers itself.
  9. Sign out/in or reboot → icon appears by itself.
- [ ] **Step 5:** Fix what the run-through shows, re-run it, commit "tray app, wiring, autostart".
