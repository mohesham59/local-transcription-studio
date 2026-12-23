import json

import pytest
from conftest import FakeRunner, fixture_text

from local_transcription_studio.audio.devices import (
    AudioDeviceManager,
    DeviceKind,
    PipeWireBackend,
    PulseBackend,
    detect_backend,
    parse_pw_dump,
)
from local_transcription_studio.errors import (
    AudioBackendUnavailableError,
    AudioDeviceError,
    DeviceKindError,
    DeviceNotFoundError,
)

ANALOG_SINK = "alsa_output.pci-0000_05_00.6.analog-stereo"
MIC = "alsa_input.pci-0000_05_00.6.analog-stereo"


# ------------------------------------------------------------------ PipeWire parsing


def test_pipewire_classifies_monitors_mics_and_virtual(pw_manager):
    devices = {d.id: d for d in pw_manager.list_devices()}
    assert devices[f"pipewire:monitor:{ANALOG_SINK}"].kind is DeviceKind.SYSTEM_MONITOR
    assert devices["pipewire:monitor:bluez_output.AA_BB.1"].kind is DeviceKind.SYSTEM_MONITOR
    assert devices[f"pipewire:source:{MIC}"].kind is DeviceKind.MICROPHONE
    assert devices["pipewire:source:input.loopback-mic"].kind is DeviceKind.VIRTUAL_SOURCE


def test_same_hardware_name_is_not_confused(pw_manager):
    """The built-in sink and mic share a description; kinds and ids must differ."""
    builtin = [d for d in pw_manager.list_devices() if d.description == "Built-in Audio Analog Stereo"]
    assert {d.kind for d in builtin} == {DeviceKind.SYSTEM_MONITOR, DeviceKind.MICROPHONE}
    assert len({d.id for d in builtin}) == 2


def test_streams_ports_and_video_are_ignored(pw_manager):
    ids = [d.id for d in pw_manager.list_devices()]
    assert not any("vlc" in i or "v4l2" in i for i in ids)
    assert len(ids) == 5  # follow-default + 2 monitors + mic + virtual


def test_pipewire_defaults_from_metadata(pw_manager):
    snap = pw_manager.snapshot(refresh=True)
    assert snap.default_sink == ANALOG_SINK  # runtime default, not the configured one
    assert snap.default_source == MIC  # value given as a JSON string is parsed too
    assert pw_manager.default_system_device().id == f"pipewire:monitor:{ANALOG_SINK}"
    assert pw_manager.default_microphone().id == f"pipewire:source:{MIC}"


def test_follow_default_entry(pw_manager):
    follow = pw_manager.list_devices()[0]
    assert follow.follow_default and follow.target is None
    assert follow.kind is DeviceKind.SYSTEM_MONITOR
    assert "Built-in Audio Analog Stereo" in follow.description


def test_no_sinks_means_no_system_device():
    snap = parse_pw_dump([])
    assert snap.devices == []
    mgr = AudioDeviceManager(PipeWireBackend(FakeRunner({"pw-dump": "[]"})))
    with pytest.raises(DeviceNotFoundError, match="No system audio output"):
        mgr.default_system_device()


def test_ids_do_not_depend_on_numeric_node_ids(pw_runner, pw_manager):
    before = {d.id for d in pw_manager.list_devices()}
    data = json.loads(fixture_text("pw_dump_laptop.json"))
    for obj in data:
        if "id" in obj:
            obj["id"] += 1000  # PipeWire renumbers nodes after a restart
    pw_runner.outputs["pw-dump"] = json.dumps(data)
    assert {d.id for d in pw_manager.list_devices()} == before


# ------------------------------------------------------------------ selection & errors


def test_get_unknown_device_gives_helpful_error(pw_manager):
    with pytest.raises(DeviceNotFoundError) as exc:
        pw_manager.get("pipewire:monitor:hdmi-that-was-unplugged")
    assert "unplugged" in exc.value.message
    assert "WH-1000XM4" in exc.value.detail


def test_disconnect_detected_on_refresh(pw_runner, pw_manager):
    bt = pw_manager.get("pipewire:monitor:bluez_output.AA_BB.1")
    assert pw_manager.is_available(bt)
    data = [o for o in json.loads(fixture_text("pw_dump_laptop.json"))
            if (o.get("info") or {}).get("props", {}).get("node.name") != "bluez_output.AA_BB.1"]
    pw_runner.outputs["pw-dump"] = json.dumps(data)
    assert not pw_manager.is_available(bt)


def test_is_available_false_when_server_down(pw_manager):
    dev = pw_manager.default_system_device()

    def broken(cmd):
        raise AudioDeviceError("server down")

    pw_manager.backend._run = broken
    assert pw_manager.is_available(dev) is False


def test_microphone_rejected_as_system_audio(pw_manager):
    mic = pw_manager.get(f"pipewire:source:{MIC}")
    with pytest.raises(DeviceKindError, match="is a microphone"):
        AudioDeviceManager.require_system_device(mic)


def test_monitor_rejected_as_microphone(pw_manager):
    mon = pw_manager.default_system_device()
    with pytest.raises(DeviceKindError, match="not a microphone"):
        AudioDeviceManager.require_microphone(mon)


def test_feedback_warnings(pw_manager):
    speakers = pw_manager.default_system_device()
    mic = pw_manager.default_microphone()
    warnings = pw_manager.feedback_warnings(speakers, mic)
    assert any("headphones" in w for w in warnings)
    assert any("loopback" in w.lower() for w in warnings)
    headphones = pw_manager.get("pipewire:monitor:bluez_output.AA_BB.1")
    assert not any("headphones" in w for w in pw_manager.feedback_warnings(headphones, mic))
    assert pw_manager.feedback_warnings(speakers, None) == []


# ------------------------------------------------------------------ capture commands


def test_pipewire_capture_command_for_monitor(pw_manager):
    cmd = pw_manager.capture_command(pw_manager.default_system_device(), client_name="LTS")
    assert cmd[0] == "pw-record"
    assert cmd[cmd.index("--target") + 1] == ANALOG_SINK
    props = cmd[cmd.index("-P") + 1]
    assert "stream.capture.sink=true" in props and "node.dont-reconnect=true" in props
    assert cmd[cmd.index("--rate") + 1] == "16000"
    assert cmd[cmd.index("--channels") + 1] == "1"
    assert cmd[cmd.index("--format") + 1] == "s16"
    assert cmd[-1] == "-"


def test_pipewire_follow_default_has_no_target_and_may_reconnect(pw_manager):
    cmd = pw_manager.capture_command(pw_manager.list_devices()[0], client_name="LTS")
    assert "--target" not in cmd
    props = cmd[cmd.index("-P") + 1]
    assert "stream.capture.sink=true" in props and "dont-reconnect" not in props


def test_pipewire_capture_command_for_mic_does_not_capture_sink(pw_manager):
    cmd = pw_manager.capture_command(pw_manager.default_microphone(), client_name="LTS")
    assert cmd[cmd.index("--target") + 1] == MIC
    assert "stream.capture.sink" not in cmd[cmd.index("-P") + 1]


# ------------------------------------------------------------------ PulseAudio backend


def test_pulse_classification_and_defaults(pulse_manager):
    devices = {d.id: d for d in pulse_manager.list_devices()}
    mon = devices[f"pulse:monitor:{ANALOG_SINK}"]
    assert mon.kind is DeviceKind.SYSTEM_MONITOR and mon.is_default
    assert mon.target == f"{ANALOG_SINK}.monitor"
    assert devices[f"pulse:source:{MIC}"].kind is DeviceKind.MICROPHONE
    assert devices["pulse:source:remapped-echo-cancel"].kind is DeviceKind.VIRTUAL_SOURCE
    assert pulse_manager.default_system_device().id == f"pulse:monitor:{ANALOG_SINK}"


def test_parec_command(pulse_manager):
    cmd = pulse_manager.capture_command(pulse_manager.default_system_device(), client_name="LTS")
    assert cmd[:2] == ["parec", f"--device={ANALOG_SINK}.monitor"]
    assert {"--format=s16le", "--rate=16000", "--channels=1", "--raw"} <= set(cmd)
    follow = pulse_manager.capture_command(pulse_manager.list_devices()[0], client_name="LTS")
    assert "--device=@DEFAULT_MONITOR@" in follow


# ------------------------------------------------------------------ backend detection


def test_detect_prefers_pipewire(monkeypatch):
    monkeypatch.delenv("LTS_AUDIO_BACKEND", raising=False)
    assert isinstance(detect_backend(lambda _: "/usr/bin/x"), PipeWireBackend)


def test_detect_falls_back_to_pulse(monkeypatch):
    monkeypatch.delenv("LTS_AUDIO_BACKEND", raising=False)
    which = lambda name: "/usr/bin/x" if name in ("pactl", "parec") else None  # noqa: E731
    assert isinstance(detect_backend(which), PulseBackend)


def test_detect_forced_pulse(monkeypatch):
    monkeypatch.setenv("LTS_AUDIO_BACKEND", "pulse")
    assert isinstance(detect_backend(lambda _: "/usr/bin/x"), PulseBackend)


def test_detect_nothing_available(monkeypatch):
    monkeypatch.delenv("LTS_AUDIO_BACKEND", raising=False)
    with pytest.raises(AudioBackendUnavailableError, match="sudo apt install"):
        detect_backend(lambda _: None)


def test_runner_errors_are_friendly():
    from local_transcription_studio.audio.devices import _default_runner

    with pytest.raises(AudioDeviceError, match="not installed"):
        _default_runner(["definitely-not-a-real-binary-xyz"])
    with pytest.raises(AudioDeviceError, match="Could not query the audio server"):
        _default_runner(["false"])


def test_pw_dump_half_written_output_is_retried(pw_runner):
    from local_transcription_studio.audio.devices import AudioDeviceManager, PipeWireBackend

    good = pw_runner.outputs["pw-dump"]
    replies = ['[{"id": 1, "type": "PipeWire:Interface:Core"', good]

    def runner(cmd):
        return replies.pop(0) if cmd == ["pw-dump"] and replies else pw_runner(cmd)

    mgr = AudioDeviceManager(PipeWireBackend(runner))
    assert mgr.system_devices()
