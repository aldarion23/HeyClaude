import asyncio

import pytest

from heyclaude.rvc import Pack
from heyclaude.voice_choice import VoiceChoice


def _pack(name):
    return Pack(name=name, path=None, version="v2", pitch=True, sample_rate=40000, frames=600, semitones=0)


class Rig:
    def __init__(self, names=("Alpha", "Beta"), saved=None, broken=()):
        self.names, self.saved, self.broken = list(names), dict(saved or {}), set(broken)
        self.converter, self.on_failure, self.shown, self.gates = "unset", None, [], {}
        self.choice = VoiceChoice(self, discover=lambda: [_pack(n) for n in self.names], load=self._load,
                                  read=lambda: dict(self.saved), write=self.saved.update, on_change=self.shown.append)

    def set_converter(self, converter, on_failure=lambda: None):       # the speaker
        self.converter, self.on_failure = converter, on_failure

    def _load(self, pack):                                             # runs in a worker thread
        gate = self.gates.get(pack.name)
        if gate:
            gate.wait(5)
        if pack.name in self.broken:
            raise RuntimeError("bad pack")
        return f"converter:{pack.name}"


async def test_names_lists_the_exported_packs():
    assert Rig().choice.names() == ["Alpha", "Beta"]


async def test_choosing_a_voice_switches_the_speaker_and_is_remembered():
    rig = Rig()
    await rig.choice.choose("Beta")
    assert rig.converter == "converter:Beta" and rig.saved == {"voice": "Beta"}
    assert rig.shown[-1] == "Beta" and rig.choice.current == "Beta"


async def test_choosing_normal_removes_the_pack():
    rig = Rig(saved={"voice": "Beta"})
    await rig.choice.restore()
    await rig.choice.choose(None)
    assert rig.converter is None and rig.saved == {"voice": None} and rig.shown[-1] is None


async def test_the_remembered_voice_comes_back_at_start():
    rig = Rig(saved={"voice": "Alpha", "other": 1})
    await rig.choice.restore()
    assert rig.converter == "converter:Alpha" and rig.shown[-1] == "Alpha"
    assert rig.saved == {"voice": "Alpha", "other": 1}


async def test_nothing_remembered_means_normal_voice_and_nothing_loaded():
    rig = Rig()
    await rig.choice.restore()
    assert rig.converter == "unset" and rig.choice.current is None


async def test_a_remembered_pack_that_is_gone_means_normal_voice_but_stays_remembered():
    rig = Rig(saved={"voice": "Gone"})
    await rig.choice.restore()
    assert rig.converter is None and rig.shown[-1] is None and rig.saved == {"voice": "Gone"}


async def test_a_pack_that_cannot_be_loaded_means_normal_voice():
    rig = Rig(broken={"Beta"})
    await rig.choice.choose("Alpha")
    await rig.choice.choose("Beta")
    assert rig.converter is None and rig.shown[-1] is None and rig.choice.current is None


async def test_a_pack_that_fails_while_speaking_shows_normal():
    rig = Rig()
    await rig.choice.choose("Alpha")
    rig.on_failure()                                   # called from the speaker's thread
    await asyncio.sleep(0.05)
    assert rig.shown[-1] is None and rig.choice.current is None


async def test_the_last_of_two_quick_choices_wins():
    import threading
    rig = Rig()
    rig.gates["Alpha"] = threading.Event()
    slow = asyncio.create_task(rig.choice.choose("Alpha"))
    await asyncio.sleep(0.05)
    await rig.choice.choose("Beta")
    rig.gates["Alpha"].set()
    await asyncio.wait_for(slow, 5)
    assert rig.converter == "converter:Beta" and rig.shown[-1] == "Beta" and rig.saved == {"voice": "Beta"}
