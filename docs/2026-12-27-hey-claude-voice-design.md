# Hey Claude — voice conversation for Claude Code (design)

Date: 2026-12-27
Status: approved and built. See "Changes during the build" at the end.

## Intent

The user wants to talk to Claude out loud on his Windows PC. Saying "Hey Claude"
wakes it; from then on it answers every thing he says, aloud, until he says
"Claude, go to sleep". The Claude that answers is the Claude Code already
installed and logged in on the PC, so it can also look at files and do work,
and needs no API key or extra billing.

## Goals

- "Hey Claude" wakes it; "Claude, go to sleep" stops it. Both work hands-free.
- While awake, a continuous spoken conversation: he talks, Claude answers aloud,
  repeat, with no further wake phrase needed and no automatic time-out.
- It is always obvious whether it is asleep or awake.
- Audio never leaves the PC. Only the recognised text of what is said while
  awake goes to Claude, the same as a typed Claude Code message.

## Non-goals (first version)

- Custom wake/sleep phrases, multiple users, voice recognition of who is speaking.
- A chat window or transcript viewer.
- macOS/Linux support.
- Dictating into other apps.

## Anti-goals

- Reacting to speech while asleep, or sending anything said while asleep anywhere.
- Changing files or running commands because of something misheard.
- Hearing its own voice through the speakers and answering itself.

## Constraints (found on the machine)

- Windows 11, NVIDIA GPU present, Claude Code 2.1.354 installed and logged in.
- Python 3.14 and Node are installed; no ANTHROPIC_API_KEY (none needed).
- Python 3.14 is very new: some audio/ML packages may not have builds for it
  yet. The builder must check and, if needed, use a separate Python 3.12/3.13
  environment for this tool.

## Approaches considered

1. **Voice for the installed Claude Code (chosen by the user).** Speech is turned
   into text locally, sent to Claude Code running in the background, and the
   reply is spoken. Uses the existing login; Claude can act on the PC. Replies
   start a little slower.
2. **Standalone chat via the Claude API.** Fastest and simplest, but needs an
   API key, is billed separately, and cannot touch files or projects.
3. **Remote-controlling the Claude desktop app's window.** Dropped: breaks
   whenever the app changes.

## How it behaves

### States

```
ASLEEP --"Hey Claude"--> AWAKE:listening --he stops talking--> AWAKE:thinking
   ^                          ^                                     |
   |                          +------- reply finished --- AWAKE:speaking
   +---- "Claude, go to sleep" (from any awake state) ----+
```

- **Asleep.** The mic is open, but each thing heard is only checked for the
  wake phrase and then thrown away. Nothing is stored or sent.
- **Wake.** A rising chime, tray icon turns green. If he said more in the same
  breath ("Hey Claude, what's the weather"), the rest is treated as the first
  message.
- **Listening.** He speaks; a pause of about 0.8 s ends his turn.
- **Thinking.** His words go to Claude. If the answer takes more than ~2 s to
  start, a quiet "working" sound plays until it does.
- **Speaking.** The reply is spoken sentence by sentence as it arrives, then
  it goes back to listening.
- **Sleep.** "Claude, go to sleep" at any point: speech stops mid-sentence, any
  work in progress is cancelled, a falling chime plays, icon turns grey. The
  phrase itself is never sent to Claude.

### Interrupting

While Claude is speaking, the mic keeps listening for exactly two things:
"Claude, stop" (stop talking, keep listening) and "Claude, go to sleep".
Everything else heard during playback is discarded. This is what prevents it
from answering its own voice coming out of the speakers. *(My call. True
talk-over would need echo cancellation; it can come later.)*

### What Claude may do

- **Freely:** answer, read files, search, look things up on the web.
- **Only after a spoken yes:** anything that changes files or runs commands.
  Claude says what it wants to do ("I'd like to edit notes.txt — yes or no?")
  and waits. Anything other than a clear "yes" counts as no. *(My call.)*
- It works from the home folder, C:\Users\you.
- It is told it is in a voice conversation: short, natural spoken answers, no
  markdown, no reading code or long paths aloud; summarise instead.

### Conversation memory

Waking within 15 minutes of going to sleep continues the same conversation;
after that, a wake starts a fresh one. *(My call.)*

### Controls

- Tray icon: grey = asleep, green = awake, amber = thinking/speaking.
- Tray menu: Wake / Sleep, Mute microphone, Start with Windows (on by default),
  Quit.
- Chimes on wake and sleep.

## How it is built (my calls — the user handed over the how)

- **One Python program** with a tray icon, living in C:\Users\you\HeyClaude.
- **Detecting speech:** a small voice-activity model (Silero VAD) cuts the mic
  stream into utterances.
- **Speech to text:** Whisper running locally on the NVIDIA card
  (faster-whisper, multilingual, so English and German both work; Claude
  answers in the language spoken).
- **Wake and sleep phrases:** recognised by transcribing each utterance and
  fuzzy-matching the start of it ("hey claude / claud / cloud / clod…"). This
  avoids training a custom wake-word model. Cost: the GPU does a little work
  whenever anyone speaks nearby.
- **Claude:** the Claude Agent SDK for Python, which drives the installed
  Claude Code with the existing login. One long-lived session per conversation,
  replies streamed, with a permission hook that implements the spoken yes/no.
- **Text to speech:** Piper, a local neural voice, fed one sentence at a time.
- **Downloads needed** (one-off, from PyPI and Hugging Face): the Python
  packages above, a Whisper model (~1.5 GB) and a Piper voice (~60 MB each for
  English and German).

### Parts

| Part | Job | Depends on |
|---|---|---|
| `audio_in` | mic capture, cut into utterances | sounddevice, Silero VAD |
| `transcriber` | utterance → text | faster-whisper |
| `phrases` | spot wake / sleep / stop / yes / no in text | nothing (pure) |
| `conversation` | the state machine above | the other parts, via interfaces |
| `claude_link` | send text, stream reply, ask permission, cancel | Claude Agent SDK |
| `speaker` | split reply into sentences, speak, stop on demand | Piper, sounddevice |
| `tray` | icon, menu, chimes, autostart | pystray |

`phrases` and `conversation` hold all the rules and are tested without a mic,
GPU or Claude (fakes stand in for the other parts). The rest are thin wrappers
checked by a short manual run-through: wake, three turns, interrupt, a
permission yes, a permission no, sleep, wake again within 15 minutes.

## Known limits

- Awake has no time-out (as asked), so while awake it will also pick up other
  people or a TV in the room and treat that as input. The green icon and the
  spoken yes/no on changes are the safeguards.
- Whisper will sometimes mishear the wake phrase; the fuzzy match is tuned to
  favour not waking by accident.
- Reply start is expected around 1.5–3 s after he stops speaking.
- Claude Code keeps its usual local history of these conversations (text only).

## Left to the builder

- Exact Whisper model size and Piper voices (choose by speed and by ear).
- Python version / environment handling for package availability.
- Pause length, fuzzy-match thresholds, chime and "working" sounds.
- Which Claude Code tools are in the "freely" list versus "needs a yes".

## Changes during the build

- **English only** (the user, during the build). German support was dropped; recognition is fixed to English.
- **Voice:** the user chose the Northern English voice (`en_GB-northern_english_male-medium`).
- **A clear yes** is only: yes, yeah, yep, yes please, do it, go ahead. "Okay" and "sure" do not count.
- **"Stop"** alone, and **"go to sleep"** alone, also work, because the microphone often clips the name.
- **While Claude is speaking**, the last 2.5 seconds of microphone audio are checked every 0.6 seconds for
  "Claude, stop" / "Claude, go to sleep", so the command is heard even if Claude's own voice keeps the
  microphone busy.
- **Every tool call is gated**, not only those Claude Code itself would ask about. Helper agents and
  background commands are refused in voice conversations.
- **The voice Claude does not load your CLAUDE.md, plugins or MCP servers**, so it behaves like a plain
  assistant rather than following coding workflows.
- **Long commands** are described in Claude's own words ("run a command described as: ...") rather than read out.
- **Headset mode:** when the microphone and the sound output are the same headset, nothing you say is
  treated as an echo, and talking over Claude interrupts it. (Before, speech that overlapped the end of
  an answer was silently discarded.)
- **Quick response:** a soft blip when a message is understood, and a short spoken filler ("One moment.")
  if the answer has not started after 1.2 seconds.
- **Going to sleep** also works when the phrase is misheard: Claude itself ends the conversation when asked.
