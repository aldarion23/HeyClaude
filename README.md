# Hey Claude

Talk to the Claude Code installed on this PC, out loud.

- Say **"Hey Claude"** to wake it. A rising chime plays and the tray icon turns green.
- Then just talk. Claude answers aloud after each thing you say, for as long as you like.
- A soft blip confirms each thing you say was heard. If the answer takes more than a moment, Claude
  says a short "One moment." first.
- Say **"Claude, stop"** (or just "stop") to cut an answer short.
- Your turn ends after two seconds of silence, so you can pause to think mid-question.
- While Claude works or speaks it does **not** listen to other talk. It still reacts to "stop", to
  "go to sleep", and to a yes/no question it asked you.
- **With a headset** you can break in with **"Hey Claude, ..."**: it stops, and what follows becomes the
  next message. Headset mode switches on by itself when the microphone and
  the sound output are the same headset; you can toggle it in the tray menu. On loudspeakers it stays
  off, because the microphone would hear Claude's own voice.
- Say **"Claude, go to sleep"** to end the conversation. A falling chime plays and the icon turns grey.

Waking it again within 15 minutes continues the same conversation; later than that starts a new one.

## What Claude may do

It answers, reads files, searches and looks things up on the web without asking. Before it changes a
file or runs a command it asks "Yes or no?" and waits. Only a clear yes allows it ("yes", "yeah, go
ahead", "yes, yes"); any word of refusal is a no. If what it hears is neither, it asks once more and
keeps waiting, so a noise or other talk never answers for you. Say **"yes to all"** to allow
everything else in the same answer without further questions; the next thing you ask starts fresh.
It works from your home folder.

## Tray icon

| Colour | Meaning |
|---|---|
| Grey | Asleep: only listening for "Hey Claude" |
| Green | Awake and listening |
| Amber | Thinking or speaking |
| Red | Microphone problem (it retries every 5 seconds) |

Right-click the icon for Wake, Sleep, Mute microphone, Headset mode, Show text on screen, Start with
Windows, and Quit.

## Text on screen

While awake, a small see-through window stays on top of everything: the state, what it understood
("You: ..."), and the answer as Claude speaks it. Drag it wherever you like; the place is remembered.
It never takes the keyboard from the program you are using, and it disappears a few seconds after
Claude goes to sleep. Switch it off with **Show text on screen** in the tray menu. The text is only
shown, never saved.

## Privacy

Speech is recognised on this PC; audio is never sent anywhere or saved. While asleep, what it hears
is only checked for the wake phrase and then discarded. While awake, the recognised text goes to
Claude like a typed message. While awake it has no time-out, so it also hears other people in the room.

## Starting and stopping

It starts with Windows (switch that off in the tray menu). To start it by hand:

    .venv\Scripts\pythonw.exe -m heyclaude

Quit from the tray menu. The log (states and errors only, no transcripts) is at
`%LOCALAPPDATA%\HeyClaude\heyclaude.log`.

## Seeing your screen

Ask about something on your screen ("Hey Claude, look at my screen, what does this error mean?") and
Claude takes one picture and answers. It needs no spoken yes, because you asked for it.

- By default it sees only the window you are working in. Say "my whole screen" for the monitor the
  mouse is on.
- It looks only when your question calls for it, never between questions. The text window shows
  "[looking at your screen]" each time, and the log notes each look (never what was on it).
- The picture is sent to Anthropic with your question, like your spoken words. Nothing is saved to disk.
- The text window itself is left out of the picture.

## Path of Exile 2 prices

Hover over an item and ask "Hey Claude, what is this worth?", or just name one ("what does a rare ring
with 90 life and 30 fire resistance cost?"). Claude reads the item from the screen, searches the official
trade site for live listings that can be bought at once, and tells you the price range.

- No sign-in is used and nothing is ever bought, sold or messaged.
- These are asking prices, not sales.
- Currency rates (Divine, Exalted) are not on that search; Claude looks those up on price-tracker
  websites instead, which are snapshots.
- The site limits how often it may be asked: searches are spaced a few seconds apart, and if the site
  says "wait", Claude tells you how long.
- League: the current challenge league. Set `POE2_LEAGUE` in `heyclaude\config.py` for another one.

## Voice packs

Claude can speak through an RVC voice pack (a `.pth` file). A pack is converted once:

    scripts\export_voice.cmd "C:\path\to\pack.pth" "Name shown in the menu"

The first run sets up a separate tool folder (`.export-env`, about 2 GB) and takes several minutes.
Afterwards: tray menu, **Voice**, **Look for new voices**, pick the name. The choice is remembered.
**Normal** goes back to the built-in voice. If a pack fails, Claude carries on in the normal voice.

- The pack file is opened in safe mode: it can contain numbers only, never code.
- Each pack adds about 0.3 s before a sentence is heard (measured on an RTX 4090).
- Too high or too low? Edit `"semitones"` in `%LOCALAPPDATA%\HeyClaude\voices\<name>.rvc.json`
  (for example `-4` or `3`) and choose the voice again.
- To remove a pack, delete its `.rvc.onnx` and `.rvc.json` there. "Test voice" is a neutral pack made
  from RVC's base model for testing; delete it whenever you like.
- Not used from RVC: the `.index` file, the "protect" setting and RVC's own pitch tracker; pitch comes
  from a simpler built-in tracker.

## Settings

`heyclaude/config.py`: the voice (`VOICE`; run `scripts/voice_samples.py` to audition others), how
long a pause ends your turn (`QUESTION_PAUSE_S`) or a command (`PAUSE_S`), the model (`CLAUDE_MODEL`), and the other timings.

## Sharing it: the installer

`dist\HeyClaude-Setup-<version>.exe` installs Hey Claude on another PC: per user, no administrator
rights, with a Start menu entry and an uninstaller. Nothing else has to be installed; it brings its own
Claude Code. On first start it opens a window to sign in to the user's **own** Claude account and
downloads the speech models once. None of your settings, voice packs or sign-in are in the installer.

What it runs on:

- **NVIDIA card**: speech recognition on the card, as here (`WHISPER_MODEL`). NVIDIA's libraries are
  not in the installer (they would triple its size); such a PC fetches them once on first start, about
  1.3 GB, checked against fixed checksums (`heyclaude\nvidia_libs.py`). If that fails, it uses the
  processor and tries again at the next start.
- **Any other PC**: speech recognition on the processor with a smaller model (`WHISPER_MODEL_CPU`),
  because the recognition library supports no other graphics cards. About a second for a short sentence.
- Voice packs run on any DirectX 12 graphics card (NVIDIA, AMD, Intel), else on the processor.

To build it (once: Inno Setup 6, and the build environment below):

    powershell -ExecutionPolicy Bypass -File packaging\build.ps1

The build environment is a second virtual environment, `.build-env`, without the development tools and
with the DirectX version of onnxruntime:

    python -m venv .build-env
    .build-env\Scripts\python -m pip install sounddevice faster-whisper piper-tts claude-agent-sdk pystray pillow numpy pywin32 pyinstaller
    .build-env\Scripts\python -m pip uninstall -y onnxruntime
    .build-env\Scripts\python -m pip install --force-reinstall --no-deps onnxruntime-directml

The built program checks itself before the installer is made (`HeyClaude.exe --selftest report.json`):
voice, speech detector, speech recognition, voice pack, Claude Code, audio devices. Set
`HEYCLAUDE_FORCE_CPU=1` to run that check as if there were no graphics card.

## Development

    .venv\Scripts\python -m pytest          # the rules, tested without microphone, GPU or Claude
    .venv\Scripts\python scripts\smoke.py mic|stt|tts|claude
    .venv\Scripts\python scripts\e2e.py     # synthesized speech through the whole chain

## License

Hey Claude is free, open source software under the GNU General Public License, version 3 or later
(see `LICENSE`). You may use, change and share it; if you share a changed version, share its source
under the same license.

The parts it uses keep their own licenses. Claude Code, which the installer includes, is Anthropic's
software and is not covered by this license; Anthropic's terms apply to it. This is an unofficial
project, not made or endorsed by Anthropic.
