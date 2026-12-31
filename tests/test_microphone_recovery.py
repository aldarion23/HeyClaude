import threading

from heyclaude.audio_in import Microphone


def test_every_microphone_loss_and_recovery_is_reported():
    events, done = [], threading.Event()
    script = iter(["fail", "work-then-fail", "work-then-fail", "stop"])

    def listen(on_open):
        step = next(script)
        if step == "stop":
            done.set()
            mic._stop.set()
            return
        if step == "work-then-fail":
            on_open()
        raise RuntimeError("device gone")

    mic = Microphone(lambda clip: None, events.append, listen=listen, retry_s=0.0, refresh=lambda: None)
    mic.start()
    assert done.wait(2)
    mic.stop()
    assert events == [True, False, True, False, True]


def test_a_detector_that_fails_to_load_is_reported_not_fatal():
    events, done = [], threading.Event()
    calls = []

    def listen(on_open):
        calls.append(1)
        if len(calls) == 1:
            raise ImportError("model missing")
        done.set()
        mic._stop.set()

    mic = Microphone(lambda clip: None, events.append, listen=listen, retry_s=0.0, refresh=lambda: None)
    mic.start()
    assert done.wait(2)
    assert events == [True]
