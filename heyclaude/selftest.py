"""Checks that every part of the program loads and works, without microphone, tray or a conversation.

    HeyClaude.exe --selftest report.json        (or: python -m heyclaude --selftest report.json)

Used after building the installer, because a second copy of the program cannot run beside the first.
"""
import json
import sys
import time
import traceback
from pathlib import Path

PHRASE = "Hey Claude, what time is it in Tokyo?"


def run(report_path: str) -> int:
    report: dict = {"frozen": bool(getattr(sys, "frozen", False)), "program": sys.executable, "checks": {}}

    def check(name: str, action) -> None:
        started = time.perf_counter()
        try:
            report["checks"][name] = {"ok": True, "result": action()}
        except Exception:
            report["checks"][name] = {"ok": False, "error": traceback.format_exc(limit=6)}
        report["checks"][name]["seconds"] = round(time.perf_counter() - started, 2)

    spoken: dict = {}

    def voice():
        from . import rvc
        from .speaker import _piper_synth
        samples, rate = _piper_synth()(PHRASE)
        spoken["audio"] = rvc.resample(samples.astype("float32"), rate, 16000)
        return f"{len(samples) / rate:.1f}s of speech at {rate} Hz"

    def detector():
        import numpy as np
        from .vad import Vad
        vad, audio = Vad(), spoken["audio"]
        speech = [vad(audio[i:i + 512]) for i in range(0, len(audio) - 512, 512)]
        vad.reset_states()
        silence = [vad(np.zeros(512, np.float32)) for _ in range(20)]
        if max(speech) < 0.8 or max(silence) > 0.3:
            raise RuntimeError(f"speech {max(speech):.2f}, silence {max(silence):.2f}")
        return f"speech {max(speech):.2f}, silence {max(silence):.2f}"

    def nvidia():
        from . import hardware
        cards, before = hardware._nvidia_cards(), bool(hardware.nvidia_folders())
        usable = hardware.ensure_nvidia()
        if cards and not usable:
            raise RuntimeError("there is an NVIDIA card, but its libraries could not be fetched")
        return {"cards": cards, "libraries were there": before, "card usable": usable}

    def recognition():
        from .audio_in import Clip
        from .transcriber import Transcriber
        transcriber = Transcriber()
        started = time.perf_counter()
        heard = transcriber.transcribe(Clip(spoken["audio"], 0.0, len(spoken["audio"]) / 16000))
        took = time.perf_counter() - started
        text = heard.text if heard else ""
        if "tokyo" not in text.lower():
            raise RuntimeError(f"heard {text!r}")
        return {"model": transcriber.model_name, "device": transcriber.device, "heard": text, "seconds": round(took, 2)}

    def voice_pack():
        from . import hardware, rvc
        packs = rvc.discover()
        if not packs:
            return {"choices": [c[0] for c in hardware.onnx_choices()], "pack": None}
        converter = rvc.load(packs[-1])
        started = time.perf_counter()
        samples, rate = converter(spoken["audio"], 16000)
        return {"choices": [c[0] for c in hardware.onnx_choices()], "pack": packs[-1].name,
                "seconds": round(time.perf_counter() - started, 2), "out": f"{len(samples) / rate:.1f}s"}

    def claude():
        from . import signin
        program = signin.cli()
        if program is None:
            raise RuntimeError("Claude Code not found")
        return {"bundled": "_bundled" in program, "signed_in": signin.signed_in()}

    def claude_sdk():
        from .claude_link import ClaudeLink

        async def never(_description: str) -> bool:
            return False
        options = ClaudeLink(never)._options()
        return sorted(options.mcp_servers)

    def audio_devices():
        import sounddevice as sd
        return len(sd.query_devices())

    def windows_parts():
        import tkinter
        import pystray
        from PIL import ImageGrab
        from win32com.client import Dispatch
        Dispatch("WScript.Shell")
        from . import autostart
        return {"tk": tkinter.TkVersion, "start_command": autostart.start_command()[0]}

    for name, action in [("voice", voice), ("speech detector", detector), ("nvidia libraries", nvidia),
                         ("speech recognition", recognition),
                         ("voice pack", voice_pack), ("claude code", claude), ("claude sdk", claude_sdk),
                         ("audio devices", audio_devices), ("windows parts", windows_parts)]:
        check(name, action)
    report["ok"] = all(c["ok"] for c in report["checks"].values())
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1
