"""Wires the microphone, speech recognition, conversation, Claude, voice and tray together."""
import asyncio
import ctypes
import logging
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from logging.handlers import RotatingFileHandler

from . import autostart
from .config import DATA_DIR, HEADSET_MODE, LOG_FILE, PAUSE_S, QUESTION_PAUSE_S
from .phrases import Intent, spot
from .ports import State, Utterance

log = logging.getLogger("heyclaude")

_ALREADY_EXISTS = 183
_SPOTTED = {Intent.STOP: "Claude, stop", Intent.SLEEP: "Claude, go to sleep"}


_SOUND_CARDS = ("realtek", "high definition", "usb audio", "sound mapper", "sound driver")


def same_headset(microphone_name: str, speaker_name: str) -> bool:
    """True if the microphone and the sound output are the same headset, so the microphone
    cannot hear Claude. A built-in sound card with both a mic and speakers does not count."""
    def device(name: str) -> str:
        start, end = name.find("("), name.rfind(")")
        return name[start + 1:end].strip().lower() if 0 <= start < end else ""
    mic, speakers = device(microphone_name), device(speaker_name)
    return bool(mic) and mic == speakers and not any(card in mic for card in _SOUND_CARDS)


def _detect_headset() -> bool:
    if HEADSET_MODE is not None:
        return HEADSET_MODE
    try:
        import sounddevice as sd
        return same_headset(sd.query_devices(kind="input")["name"], sd.query_devices(kind="output")["name"])
    except Exception as exc:
        log.error("could not look at the audio devices: %s", exc)
        return False


def _single_instance() -> object | None:
    """A named lock; None if another copy is already running."""
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, "HeyClaudeVoice")
    if ctypes.windll.kernel32.GetLastError() == _ALREADY_EXISTS:
        return None
    return handle


def _no_console_windows() -> None:
    """This program has no console, so Windows would open a new console window for every
    console program it starts (Claude Code is one). Start them without a window instead."""
    original = subprocess.Popen.__init__

    def quiet_init(self, *args, **kwargs):
        if not kwargs.get("creationflags"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        original(self, *args, **kwargs)

    subprocess.Popen.__init__ = quiet_init


def _setup_logging() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(LOG_FILE, maxBytes=500_000, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.WARNING, handlers=[handler])
    log.setLevel(logging.INFO)                         # our own states and errors, never transcripts


async def _run(tray_holder: list) -> None:
    from .audio_in import Clip, Microphone
    from .claude_link import ClaudeLink
    from .conversation import Conversation
    from .overlay import Overlay
    from . import settings
    from .speaker import PiperSpeaker
    from .transcriber import Transcriber
    from .tray import Tray
    from . import rvc
    from .voice_choice import VoiceChoice

    loop = asyncio.get_running_loop()
    quit_requested = asyncio.Event()
    # Everything that happens to the conversation goes through this one queue, in order:
    # utterances from the microphone and clicks from the tray menu.
    events: asyncio.Queue = asyncio.Queue()
    conversation: Conversation | None = None
    microphone: Microphone | None = None
    mic_lost = False

    def tray_action(name: str) -> None:                # tray thread
        loop.call_soon_threadsafe(events.put_nowait, name)

    def on_mute(muted: bool) -> None:                  # tray thread
        if microphone is not None:
            microphone.muted = muted

    def on_headset(on: bool) -> None:                  # tray thread
        def apply() -> None:
            if conversation is not None:
                conversation.echo_free = on
            log.info("headset mode: %s", on)
        loop.call_soon_threadsafe(apply)

    def on_diagnostics(on: bool) -> None:              # tray thread
        def apply() -> None:
            if conversation is not None:
                conversation.log_short_phrases = on
            log.info("diagnostics (short phrases are logged): %s", on)
        loop.call_soon_threadsafe(apply)

    voice_choice = None

    def on_voice(name: str | None) -> None:            # tray thread
        def apply() -> None:
            if voice_choice is not None:
                voice_tasks.add(task := loop.create_task(voice_choice.choose(name)))
                task.add_done_callback(voice_tasks.discard)
        loop.call_soon_threadsafe(apply)

    def on_captions(on: bool) -> None:                 # tray thread
        overlay.set_enabled(on)
        try:
            settings.save(settings.load() | {"captions": on})
        except OSError as exc:
            log.error("could not remember the text-on-screen choice: %s", exc)

    def on_sign_in() -> None:                          # tray thread
        from . import signin
        try:
            if not signin.open_window():
                tray.notify("Claude Code was not found on this PC.")
        except Exception as exc:
            log.error("could not open the sign-in window: %s", exc)

    voice_tasks: set = set()
    headset = _detect_headset()
    captions = settings.load().get("captions") is not False
    overlay = Overlay(enabled=captions)
    tray = Tray(on_wake=lambda: tray_action("wake"), on_sleep=lambda: tray_action("sleep"),
                on_mute=on_mute, on_quit=lambda: loop.call_soon_threadsafe(quit_requested.set),
                on_headset=on_headset, headset=headset, on_diagnostics=on_diagnostics,
                voices=lambda: [pack.name for pack in rvc.discover()], on_voice=on_voice,
                on_captions=on_captions, captions=captions, on_sign_in=on_sign_in)
    tray_holder.extend([tray, overlay])
    tray.start()
    overlay.start()
    _first_start_notice(tray)

    class Ui:
        """The tray and the text on screen, except that a microphone problem keeps the icon red."""
        def show(self, state: State) -> None:
            if not mic_lost:
                tray.show(state)
            overlay.show(state)
        chime, working, heard = tray.chime, tray.working, tray.heard
        user_said, claude_said, clear_text = overlay.user_said, overlay.claude_said, overlay.clear_text

    # Loading the voice and the speech model takes a few seconds.
    speaker = await loop.run_in_executor(None, PiperSpeaker)
    shown = [-1]

    def on_download(fraction: float) -> None:          # worker thread
        percent = int(fraction * 100)
        if percent != shown[0]:
            shown[0] = percent
            tray.status(f"downloading for your NVIDIA card, {percent}%")

    from . import hardware
    await loop.run_in_executor(None, hardware.ensure_nvidia, on_download)
    tray.status("starting")
    transcriber = await loop.run_in_executor(None, Transcriber)
    voice_choice = VoiceChoice(speaker, on_change=tray.show_voice)
    await voice_choice.restore()
    claude = ClaudeLink(lambda description: conversation.ask_permission(description),
                        on_screen_look=lambda: overlay.claude_said("[looking at your screen]"))
    conversation = Conversation(claude, speaker, Ui())
    conversation.echo_free = tray.headset
    conversation.log_short_phrases = tray.diagnostics
    log.info("headset mode: %s", tray.headset)
    transcribing = ThreadPoolExecutor(max_workers=1, thread_name_prefix="transcribe")
    peek_pending = threading.Event()

    def transcribe(clip: Clip) -> Utterance | None:
        try:
            return transcriber.transcribe(clip)
        except Exception as exc:
            log.error("transcription failed: %s", type(exc).__name__)
            return None

    def on_clip(clip: Clip) -> None:                   # microphone thread
        queued = time.monotonic()

        def work() -> None:
            utterance = transcribe(clip)
            now = time.monotonic()
            log.info("clip: %.1fs of speech, waited %.1fs, ready %.1fs after it ended%s",   # no content
                     clip.ended - clip.started, now - queued, now - clip.ended,
                     "" if utterance else ", dropped as noise")
            if utterance is not None:
                loop.call_soon_threadsafe(events.put_nowait, utterance)
        transcribing.submit(work)

    def on_speech_start() -> None:                     # microphone thread
        loop.call_soon_threadsafe(events.put_nowait, "speech")

    def on_peek(clip: Clip) -> None:                   # microphone thread, while Claude is speaking
        if peek_pending.is_set():
            return                                     # still busy with the previous look
        peek_pending.set()

        def work() -> None:
            try:
                utterance = transcribe(clip)
                command = _SPOTTED.get(spot(utterance.text)) if utterance else None
                if command:
                    loop.call_soon_threadsafe(events.put_nowait, Utterance(command, clip.started, clip.ended))
            finally:
                peek_pending.clear()
        transcribing.submit(work)

    def on_mic_error(lost: bool) -> None:              # microphone thread
        def update() -> None:
            nonlocal mic_lost
            mic_lost = lost
            tray.show(State.ERROR if lost else conversation.state)
        loop.call_soon_threadsafe(update)

    async def process() -> None:
        while True:
            event = await events.get()
            try:
                if event == "wake":
                    await conversation.wake()
                elif event == "sleep":
                    await conversation.sleep()
                elif event == "speech":
                    await conversation.speech_started()
                else:
                    await conversation.handle(event)
            except Exception:
                log.exception("could not handle an event")

    microphone = Microphone(on_clip, on_mic_error, on_peek=on_peek, on_speech_start=on_speech_start,
                            # a question may contain thinking pauses; commands should be quick
                            pause=lambda: QUESTION_PAUSE_S if conversation.waiting_for_user else PAUSE_S,
                            # looking for commands inside Claude's own voice is only needed on loudspeakers
                            peeking=lambda: not conversation.echo_free and speaker.last_audio_end == math.inf)
    microphone.muted = tray.muted                      # in case Mute was clicked while loading
    microphone.start()
    tray.show(State.ASLEEP)
    log.info("ready")
    processor = asyncio.create_task(process())
    sign_in_check = asyncio.create_task(_offer_sign_in(loop, tray))

    await quit_requested.wait()
    log.info("quitting")
    sign_in_check.cancel()
    processor.cancel()
    await conversation.sleep()
    microphone.stop()
    await conversation.settle()
    await claude.reset()


def _first_start_notice(tray) -> None:
    """Say why the first start takes long: the speech models are fetched once."""
    from . import hardware, nvidia_libs
    from .config import VOICE, VOICE_DIR
    if hardware._nvidia_cards() > 0 and not hardware.nvidia_folders():
        tray.notify(f"First start: downloading the speech models and the libraries for your NVIDIA card "
                    f"(about {nvidia_libs.TOTAL_GB + 1.7:.0f} GB). This can take a while; the icon turns grey "
                    f"when Hey Claude is ready.")
    elif not (VOICE_DIR / f"{VOICE}.onnx").exists():
        tray.notify("First start: downloading the speech models. This can take several minutes; "
                    "the icon turns grey when Hey Claude is ready.")


async def _offer_sign_in(loop, tray) -> None:
    """If this PC is not signed in to Claude, say so, and open the sign-in window the first time."""
    from . import signin
    if await loop.run_in_executor(None, signin.signed_in) is not False:
        return
    log.info("not signed in to Claude")
    offered = DATA_DIR / "sign-in-offered"
    if offered.exists():
        tray.notify("Not signed in to Claude. Right-click this icon and choose Sign in to Claude.")
        return
    offered.touch()
    tray.notify("Hey Claude needs your Claude account. Sign in in the window that just opened.")
    signin.open_window()


def main() -> None:
    if "--selftest" in sys.argv:
        from . import selftest
        _setup_logging()
        sys.exit(selftest.run(sys.argv[sys.argv.index("--selftest") + 1]))
    if "--remove-autostart" in sys.argv:                   # the uninstaller asks for this
        try:
            autostart.disable_if_ours()
        except Exception:
            pass
        return
    lock = _single_instance()
    if lock is None:
        return
    _setup_logging()
    _no_console_windows()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)     # or the text on screen is blurred on a scaled display
    except Exception:
        pass
    first_run_marker = DATA_DIR / "installed"
    if not first_run_marker.exists():
        try:
            autostart.enable()
            first_run_marker.touch()
        except Exception as exc:
            log.error("could not enable start-with-Windows: %s", exc)
    tray_holder: list = []
    failed = False
    try:
        asyncio.run(_run(tray_holder))
    except Exception:
        log.exception("crashed")
        failed = True
    finally:
        for tray in tray_holder:                       # otherwise the icon's thread keeps us alive
            try:
                tray.stop()
            except Exception:
                pass
    if failed:
        ctypes.windll.user32.MessageBoxW(
            None, f"Hey Claude could not start or has stopped.\nDetails are in {LOG_FILE}", "Hey Claude", 0x10)
        sys.exit(1)
