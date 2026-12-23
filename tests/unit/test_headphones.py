"""Headphone use: active output port, connection type, "Follow current output", and the
recorder's output watcher (switching between speakers and headphones while recording)."""

import json
import threading

from conftest import FakeRunner, fixture_text

from local_transcription_studio.audio.devices import (
    AudioDeviceManager,
    DeviceKind,
    PipeWireBackend,
    PulseBackend,
    parse_pactl_sources,
    parse_pw_dump,
)
from local_transcription_studio.audio.recorder import ROUTE, AudioRecordingManager, _Session

ANALOG = "alsa_output.pci-0000_05_00.6.analog-stereo"
BT = "bluez_output.AA_BB.1"
USB = "alsa_output.usb-Headset-00.analog-stereo"


def graph(default_sink=ANALOG, port="Headphones", with_bt=True, with_usb=True):
    """The laptop fixture, with sound-card routes as pw-dump reports them (a real machine here showed
    Route {direction: Output, description: Speakers, device: 3} and an unplugged Headphones route)."""
    objs = [o for o in json.loads(fixture_text("pw_dump_laptop.json"))
            if with_bt or ((o.get("info") or {}).get("props") or {}).get("node.name") != BT]
    for o in objs:
        props = (o.get("info") or {}).get("props") or {}
        if props.get("node.name") == ANALOG:
            props.update({"device.id": 48, "card.profile.device": 3})
        if o.get("type") == "PipeWire:Interface:Metadata":
            for e in o.get("metadata") or []:
                if e.get("key") == "default.audio.sink":
                    e["value"] = {"name": default_sink}
    objs.append({"id": 48, "type": "PipeWire:Interface:Device", "info": {
        "props": {"media.class": "Audio/Device", "device.api": "alsa", "device.bus": "pci"},
        "params": {"Route": [{"direction": "Input", "description": "Internal Microphone", "device": 0},
                             {"direction": "Output", "description": port, "device": 3}]}}})
    if with_usb:
        objs.append({"id": 90, "type": "PipeWire:Interface:Device", "info": {
            "props": {"media.class": "Audio/Device", "device.api": "alsa", "device.bus": "usb"}, "params": {}}})
        objs.append({"id": 91, "type": "PipeWire:Interface:Node", "info": {"props": {
            "media.class": "Audio/Sink", "node.name": USB, "node.description": "USB Headset Analog Stereo",
            "device.api": "alsa", "device.id": 90}}})
    return objs


def manager(**kw):
    state = {"objs": graph(**kw)}
    runner = FakeRunner({})
    runner.outputs = _Live(state)
    return AudioDeviceManager(PipeWireBackend(runner)), state


class _Live(dict):
    """FakeRunner outputs that always return the current graph."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def __getitem__(self, key):
        return json.dumps(self.state["objs"])


# ------------------------------------------------------------------ port and connection type
def test_active_port_and_connection_are_read_from_the_audio_server():
    snap = parse_pw_dump(graph(port="Headphones"))
    analog = snap.output(ANALOG)
    assert analog.port == "Headphones" and analog.connection == "built-in"
    assert analog.label.startswith("System audio: ") and "· Headphones (built-in)" in analog.label
    assert snap.output(BT).connection == "Bluetooth"
    assert snap.output(USB).connection == "USB"
    assert snap.current_output.sink_name == ANALOG


def test_follow_entry_names_the_current_output_and_its_port():
    follow = parse_pw_dump(graph(port="Speakers")).devices[0]
    assert follow.follow_default and "now: " in follow.description and "Speakers" in follow.description


def test_wired_headphones_are_the_same_output_as_the_speakers():
    # plugging into the jack only switches the port: the same monitor (same id) records it
    a = {d.id for d in parse_pw_dump(graph(port="Speakers")).devices}
    b = {d.id for d in parse_pw_dump(graph(port="Headphones")).devices}
    assert a == b


def test_pulse_active_port_from_sinks():
    sources = json.loads(fixture_text("pactl_sources.json"))
    monitor_of = next(s["monitor_of_sink"] for s in sources if s.get("monitor_of_sink") not in (None, "n/a"))
    sinks = [{"name": monitor_of, "active_port": "analog-output-headphones",
              "ports": [{"name": "analog-output-speaker", "description": "Speakers"},
                        {"name": "analog-output-headphones", "description": "Headphones"}]}]
    snap = parse_pactl_sources(sources, monitor_of, None, sinks)
    assert snap.output(monitor_of).port == "Headphones"
    assert parse_pactl_sources(sources, monitor_of, None).output(monitor_of).port is None  # optional


def test_pulse_port_lookup_failure_does_not_break_discovery():
    runner = FakeRunner({"pactl -f json list sources": fixture_text("pactl_sources.json"),
                         "pactl get-default-sink": "x\n", "pactl get-default-source": "y\n"})
    devices = PulseBackend(runner).snapshot().devices   # "list sinks" is missing: KeyError in the fake
    assert any(d.kind is DeviceKind.SYSTEM_MONITOR for d in devices)


def test_preferred_device_is_follow_current_output():
    mgr, _ = manager()
    assert mgr.preferred_system_device().follow_default
    assert not mgr.default_system_device().follow_default   # the explicit default is unchanged


# ------------------------------------------------------------------ the output watcher
def watch(device_id, **kw):
    mgr, state = manager(**kw)
    rec = AudioRecordingManager(mgr)
    dev = mgr.get(device_id)
    s = _Session(output_dir=None, mode=None, sources={}, writers={}, meters={}, mixer=None)
    return rec, s, dev, state


def test_switching_to_bluetooth_while_recording_the_speakers_is_reported():
    rec, s, dev, state = watch(f"pipewire:monitor:{ANALOG}")
    assert rec.check_output(s, dev) is None
    state["objs"] = graph(default_sink=BT)           # the headset connects and becomes the default
    note = rec.check_output(s, dev)
    assert note and "is being recorded" in note and "Follow current output" in note
    assert s.output and "Bluetooth" in s.output


def test_follow_current_output_needs_no_warning_on_pipewire():
    rec, s, dev, state = watch("pipewire:monitor:@default-output")
    state["objs"] = graph(default_sink=BT)
    assert rec.check_output(s, dev) is None          # WirePlumber moves the stream itself
    assert "Bluetooth" in s.output


def test_recorded_output_disappearing_is_reported():
    rec, s, dev, state = watch(f"pipewire:monitor:{BT}", default_sink=BT)
    state["objs"] = graph(default_sink=ANALOG, with_bt=False)   # the headset is turned off
    assert "no longer available" in rec.check_output(s, dev)


def test_no_output_at_all_is_reported_in_follow_mode():
    rec, s, dev, state = watch("pipewire:monitor:@default-output")
    state["objs"] = [o for o in graph(with_bt=False, with_usb=False)
                     if ((o.get("info") or {}).get("props") or {}).get("media.class") != "Audio/Sink"]
    assert "No output device" in rec.check_output(s, dev)


def test_watcher_thread_sets_and_clears_its_message():
    rec, s, dev, state = watch(f"pipewire:monitor:{ANALOG}")
    state["objs"] = graph(default_sink=BT)
    rec._watch_stop = threading.Event()
    rec._watch_stop.set()                     # run one round only
    rec._watch_output(s, dev)
    assert ROUTE in s.transient
    state["objs"] = graph(default_sink=ANALOG)
    rec._watch_output(s, dev)
    assert ROUTE not in s.transient


def test_watcher_opens_no_audio_stream():
    rec, s, dev, state = watch(f"pipewire:monitor:{ANALOG}")
    calls = rec.devices.backend._run.calls
    rec.check_output(s, dev)
    assert calls and all(c == ["pw-dump"] for c in calls)


def test_live_panel_shows_where_sound_plays_and_what_is_recorded():
    from local_transcription_studio.app.controller import LiveSnapshot
    from local_transcription_studio.ui import render
    snap = LiveSnapshot("recording", "running", 5.0, {"system": (-20.0, -6.0)},
                        {"system": "System audio: Follow current output (now: X)"}, "system_only",
                        1, 1, 0, 0, 0.0, 0.0, "ar", 1.0, (), (), None, (), 0, "m", 15.0,
                        output="Buds · Headset (Bluetooth)")
    html = render.levels_html(snap)
    assert "Sound plays on: <b>Buds · Headset (Bluetooth)</b>" in html and "Recording: <b>Follow current output" in html
