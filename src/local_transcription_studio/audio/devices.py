"""Audio Device Manager.

Discovers capture-capable devices through one of two backends:

* ``PipeWireBackend`` – native PipeWire tools (``pw-dump`` / ``pw-record``),
  available on a stock Ubuntu 24.04 install.
* ``PulseBackend`` – PulseAudio protocol tools (``pactl`` / ``parec``, package
  ``pulseaudio-utils``). Works against real PulseAudio and against
  PipeWire's ``pipewire-pulse`` compatibility server.

Devices are classified into three kinds, decided from the audio server's own
metadata (media class / ``monitor_of_sink``), never from names or indexes:

* ``SYSTEM_MONITOR`` – the monitor of an output device: exactly what is being
  played to the speakers/headphones. This is how desktop audio is captured
  without a microphone.
* ``MICROPHONE`` – a physical input (built-in mic, USB/Bluetooth headset mic).
* ``VIRTUAL_SOURCE`` – software sources (loopback, null-sink, echo-cancel).
"""

from __future__ import annotations

import json
import time
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Protocol

from ..errors import (
    AudioBackendUnavailableError,
    AudioDeviceError,
    DeviceKindError,
    DeviceNotFoundError,
)
from . import CHANNELS, SAMPLE_RATE

log = logging.getLogger(__name__)

Runner = Callable[[list[str]], str]

FOLLOW_DEFAULT_SUFFIX = "@default-output"


class DeviceKind(str, Enum):
    SYSTEM_MONITOR = "system_monitor"
    MICROPHONE = "microphone"
    VIRTUAL_SOURCE = "virtual_source"


@dataclass(frozen=True)
class AudioDevice:
    """A capturable audio source.

    ``id`` is stable across refreshes (built from the server-side node/source
    name, never from a numeric index). ``target`` is what the capture tool is
    pointed at; ``None`` means "follow the current default output".
    """

    id: str
    target: str | None
    description: str
    kind: DeviceKind
    backend: str
    is_default: bool = False
    follow_default: bool = False
    sink_name: str | None = None  # for monitors: the output device being monitored
    node_id: int | None = None  # transient server id, display only
    api: str | None = None  # alsa, bluez5, ...
    form_factor: str | None = None  # internal, headphone, headset, ...
    port: str | None = None  # for outputs: the active port as the audio server names it ("Headphones")
    bus: str | None = None  # pci, usb, bluetooth, ...

    @property
    def connection(self) -> str | None:
        """How the output is connected, from the audio server's metadata: Bluetooth, USB, HDMI, built-in."""
        if self.api == "bluez5" or self.bus == "bluetooth":
            return "Bluetooth"
        if self.bus == "usb":
            return "USB"
        if self.port and "hdmi" in self.port.lower() or "hdmi" in (self.sink_name or "").lower():
            return "HDMI"
        if self.api == "alsa" and self.bus in (None, "pci"):
            return "built-in"
        return None

    @property
    def output_text(self) -> str:
        """The output as a person knows it: "Family 17h … Analog Stereo · Headphones (built-in)"."""
        extra = " · ".join(x for x in (self.port,) if x)
        conn = f" ({self.connection})" if self.connection else ""
        return f"{self.description}{' · ' + extra if extra else ''}{conn}"

    @property
    def is_system_audio(self) -> bool:
        return self.kind in (DeviceKind.SYSTEM_MONITOR, DeviceKind.VIRTUAL_SOURCE)

    @property
    def label(self) -> str:
        prefix = {
            DeviceKind.SYSTEM_MONITOR: "System audio",
            DeviceKind.MICROPHONE: "Microphone",
            DeviceKind.VIRTUAL_SOURCE: "Virtual source",
        }[self.kind]
        default = " (default)" if self.is_default and not self.follow_default else ""
        if self.kind is DeviceKind.SYSTEM_MONITOR and not self.follow_default:
            return f"{prefix}: {self.output_text}{default}"
        return f"{prefix}: {self.description}{default}"


@dataclass
class DeviceSnapshot:
    devices: list[AudioDevice]
    default_sink: str | None = None
    default_source: str | None = None
    loopback_nodes: list[str] = field(default_factory=list)

    def output(self, sink_name: str | None) -> AudioDevice | None:
        """The monitor entry of an output device (not the "Follow" entry)."""
        return next((d for d in self.devices if d.kind is DeviceKind.SYSTEM_MONITOR and not d.follow_default
                     and d.sink_name == sink_name), None) if sink_name else None

    @property
    def current_output(self) -> AudioDevice | None:
        """Where the computer's sound plays now (the default output)."""
        return self.output(self.default_sink)


class DeviceBackend(Protocol):
    name: str

    def snapshot(self) -> DeviceSnapshot: ...

    def capture_command(self, device: AudioDevice, *, client_name: str) -> list[str]: ...


def _default_runner(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except FileNotFoundError as exc:
        raise AudioDeviceError(
            f"The audio tool '{cmd[0]}' is not installed.", detail=str(exc)
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDeviceError(
            "The audio server did not answer in time. Is PipeWire running? "
            "Check with: systemctl --user status pipewire wireplumber",
            detail=" ".join(cmd),
        ) from exc
    if proc.returncode != 0:
        raise AudioDeviceError(
            "Could not query the audio server. Is PipeWire/PulseAudio running? "
            "Check with: systemctl --user status pipewire pipewire-pulse wireplumber",
            detail=f"{' '.join(cmd)} exited {proc.returncode}: {proc.stderr.strip()[:300]}",
        )
    return proc.stdout


# --------------------------------------------------------------------------- PipeWire


class PipeWireBackend:
    """Discovery via ``pw-dump``; capture via ``pw-record``."""

    name = "pipewire"

    def __init__(self, runner: Runner | None = None) -> None:
        self._run = runner or _default_runner

    def snapshot(self) -> DeviceSnapshot:
        # pw-dump can print a half-written graph while streams appear or disappear: retry briefly
        for attempt in range(3):
            raw = self._run(["pw-dump"])
            try:
                objects = json.loads(raw)
                break
            except json.JSONDecodeError as exc:
                if attempt == 2:
                    raise AudioDeviceError("PipeWire returned unreadable device data.", detail=str(exc)) from exc
                time.sleep(0.15)
        return parse_pw_dump(objects)

    def capture_command(self, device: AudioDevice, *, client_name: str) -> list[str]:
        props = [f'node.name="{client_name}"', f'media.name="{client_name}"']
        if device.kind is DeviceKind.SYSTEM_MONITOR:
            props.append("stream.capture.sink=true")
        if not device.follow_default:
            # An explicit device must never silently fall back to another one
            # (e.g. the microphone) when it disappears.
            props.append("node.dont-reconnect=true")
        cmd = ["pw-record"]
        if device.target is not None:
            cmd += ["--target", device.target]
        cmd += [
            "-P", "{ " + " ".join(props) + " }",
            "--rate", str(SAMPLE_RATE),
            "--channels", str(CHANNELS),
            "--format", "s16",
            "--latency", "100ms",
            "-",
        ]
        return cmd


def _pw_metadata_name(value: object) -> str | None:
    if isinstance(value, dict):
        return value.get("name")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value or None
        if isinstance(parsed, dict):
            return parsed.get("name")
    return None


def _int(value: object) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def parse_pw_dump(objects: Iterable[dict]) -> DeviceSnapshot:
    objects = list(objects)
    default_sink = default_source = None
    for obj in objects:
        if obj.get("type") == "PipeWire:Interface:Metadata" and (obj.get("props") or {}).get("metadata.name") == "default":
            for entry in obj.get("metadata") or []:
                if entry.get("key") == "default.audio.sink":
                    default_sink = _pw_metadata_name(entry.get("value"))
                elif entry.get("key") == "default.audio.source":
                    default_source = _pw_metadata_name(entry.get("value"))

    # Sound cards: their bus, and the active output port of each card profile device ("Route").
    card_bus: dict[int, str] = {}
    routes: dict[tuple[int, int], str] = {}
    for obj in objects:
        if obj.get("type") != "PipeWire:Interface:Device":
            continue
        info = obj.get("info") or {}
        if (info.get("props") or {}).get("device.bus"):
            card_bus[obj.get("id")] = info["props"]["device.bus"]
        for r in (info.get("params") or {}).get("Route") or []:
            if isinstance(r, dict) and r.get("direction") == "Output" and r.get("description"):
                routes[(obj.get("id"), r.get("device"))] = r["description"]

    devices: list[AudioDevice] = []
    loopbacks: list[str] = []
    sink_descriptions: dict[str, str] = {}
    for obj in objects:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props = (obj.get("info") or {}).get("props") or {}
        media_class = props.get("media.class") or ""
        node_name = props.get("node.name")
        if not node_name:
            continue
        desc = props.get("node.description") or props.get("node.nick") or node_name
        if "loopback" in node_name.lower() or "loopback" in str(props.get("factory.name", "")).lower():
            loopbacks.append(desc)
        card = _int(props.get("device.id"))
        common = dict(
            backend=PipeWireBackend.name,
            node_id=obj.get("id"),
            api=props.get("device.api"),
            form_factor=props.get("device.form-factor"),
            bus=props.get("device.bus") or card_bus.get(card),
        )
        if media_class in ("Audio/Sink", "Audio/Duplex"):
            port = routes.get((card, _int(props.get("card.profile.device"))))
            dev = AudioDevice(
                id=f"pipewire:monitor:{node_name}",
                target=node_name,
                description=desc,
                kind=DeviceKind.SYSTEM_MONITOR,
                is_default=node_name == default_sink,
                sink_name=node_name,
                port=port,
                **common,
            )
            sink_descriptions[node_name] = dev.output_text
            devices.append(dev)
        if media_class in ("Audio/Source", "Audio/Duplex"):
            devices.append(
                AudioDevice(
                    id=f"pipewire:source:{node_name}",
                    target=node_name,
                    description=desc,
                    kind=DeviceKind.MICROPHONE,
                    is_default=node_name == default_source,
                    **common,
                )
            )
        elif media_class == "Audio/Source/Virtual":
            devices.append(
                AudioDevice(
                    id=f"pipewire:source:{node_name}",
                    target=node_name,
                    description=desc,
                    kind=DeviceKind.VIRTUAL_SOURCE,
                    is_default=node_name == default_source,
                    **common,
                )
            )

    if sink_descriptions:
        current = sink_descriptions.get(default_sink or "", None)
        suffix = f" (now: {current})" if current else ""
        devices.insert(
            0,
            AudioDevice(
                id=f"pipewire:monitor:{FOLLOW_DEFAULT_SUFFIX}",
                target=None,
                description=f"Follow current output{suffix}",
                kind=DeviceKind.SYSTEM_MONITOR,
                backend=PipeWireBackend.name,
                follow_default=True,
                sink_name=default_sink,
            ),
        )
    return DeviceSnapshot(devices, default_sink, default_source, loopbacks)


# --------------------------------------------------------------------------- PulseAudio


class PulseBackend:
    """Discovery via ``pactl -f json``; capture via ``parec``."""

    name = "pulse"

    def __init__(self, runner: Runner | None = None) -> None:
        self._run = runner or _default_runner

    def snapshot(self) -> DeviceSnapshot:
        try:
            sources = json.loads(self._run(["pactl", "-f", "json", "list", "sources"]))
        except json.JSONDecodeError as exc:
            raise AudioDeviceError("PulseAudio returned unreadable device data.", detail=str(exc)) from exc
        default_sink = self._run(["pactl", "get-default-sink"]).strip() or None
        default_source = self._run(["pactl", "get-default-source"]).strip() or None
        try:  # the active port of each output ("Headphones"); only for display
            sinks = json.loads(self._run(["pactl", "-f", "json", "list", "sinks"]))
        except Exception:  # display only: never let it break device discovery
            sinks = []
        return parse_pactl_sources(sources, default_sink, default_source, sinks)

    def capture_command(self, device: AudioDevice, *, client_name: str) -> list[str]:
        target = device.target if device.target is not None else "@DEFAULT_MONITOR@"
        return [
            "parec",
            f"--device={target}",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            f"--channels={CHANNELS}",
            "--raw",
            "--latency-msec=100",
            f"--client-name={client_name}",
            f"--stream-name={client_name}",
        ]


def parse_pactl_sources(
    sources: Iterable[dict], default_sink: str | None, default_source: str | None,
    sinks: Iterable[dict] = (),
) -> DeviceSnapshot:
    ports: dict[str, str] = {}
    for sink in sinks or ():
        active = sink.get("active_port")
        for p in sink.get("ports") or []:
            if p.get("name") == active and p.get("description"):
                ports[sink.get("name")] = p["description"]
    devices: list[AudioDevice] = []
    loopbacks: list[str] = []
    default_sink_desc = None
    for src in sources:
        name = src.get("name")
        if not name:
            continue
        props = src.get("properties") or {}
        desc = src.get("description") or name
        monitor_of = src.get("monitor_of_sink")
        driver = str(src.get("driver") or "")
        if "loopback" in driver or "loopback" in name.lower():
            loopbacks.append(desc)
        common = dict(
            backend=PulseBackend.name,
            node_id=src.get("index"),
            api=props.get("device.api"),
            form_factor=props.get("device.form_factor"),
            bus=props.get("device.bus"),
        )
        if monitor_of and monitor_of != "n/a":
            dev = AudioDevice(
                id=f"pulse:monitor:{monitor_of}",
                target=name,
                description=desc,
                kind=DeviceKind.SYSTEM_MONITOR,
                is_default=monitor_of == default_sink,
                sink_name=monitor_of,
                port=ports.get(monitor_of),
                **common,
            )
            if monitor_of == default_sink:
                default_sink_desc = dev.output_text
            devices.append(dev)
        else:
            physical = bool(props.get("device.api")) or props.get("device.class") == "sound"
            devices.append(
                AudioDevice(
                    id=f"pulse:source:{name}",
                    target=name,
                    description=desc,
                    kind=DeviceKind.MICROPHONE if physical else DeviceKind.VIRTUAL_SOURCE,
                    is_default=name == default_source,
                    **common,
                )
            )
    if any(d.kind is DeviceKind.SYSTEM_MONITOR for d in devices):
        suffix = f" (now: {default_sink_desc})" if default_sink_desc else ""
        devices.insert(
            0,
            AudioDevice(
                id=f"pulse:monitor:{FOLLOW_DEFAULT_SUFFIX}",
                target=None,
                description=f"Follow current output{suffix}",
                kind=DeviceKind.SYSTEM_MONITOR,
                backend=PulseBackend.name,
                follow_default=True,
                sink_name=default_sink,
            ),
        )
    return DeviceSnapshot(devices, default_sink, default_source, loopbacks)


# --------------------------------------------------------------------------- manager


def detect_backend(which: Callable[[str], str | None] = shutil.which) -> DeviceBackend:
    """Pick a backend. ``LTS_AUDIO_BACKEND=pipewire|pulse`` forces one."""
    forced = os.environ.get("LTS_AUDIO_BACKEND", "").strip().lower()
    if forced == "auto":
        forced = ""
    pw_ok = bool(which("pw-dump") and which("pw-record"))
    pulse_ok = bool(which("pactl") and which("parec"))
    if forced == "pipewire" and pw_ok or (not forced and pw_ok):
        return PipeWireBackend()
    if forced in ("pulse", "") and pulse_ok:
        return PulseBackend()
    raise AudioBackendUnavailableError(
        "No supported audio capture tools were found. Install them with: "
        "sudo apt install pipewire-bin   (or: sudo apt install pulseaudio-utils)",
        detail=f"forced={forced or 'auto'} pipewire_tools={pw_ok} pulse_tools={pulse_ok}",
    )


class AudioDeviceManager:
    """Device discovery, selection and validation."""

    def __init__(self, backend: DeviceBackend | None = None) -> None:
        self.backend = backend or detect_backend()
        self._snapshot: DeviceSnapshot | None = None

    # -- discovery ---------------------------------------------------------
    def refresh(self) -> DeviceSnapshot:
        self._snapshot = self.backend.snapshot()
        log.debug("Discovered %d audio devices via %s", len(self._snapshot.devices), self.backend.name)
        return self._snapshot

    def snapshot(self, refresh: bool = False) -> DeviceSnapshot:
        if refresh or self._snapshot is None:
            return self.refresh()
        return self._snapshot

    def list_devices(self, kind: DeviceKind | None = None, refresh: bool = True) -> list[AudioDevice]:
        devices = self.snapshot(refresh).devices
        return [d for d in devices if kind is None or d.kind is kind]

    def system_devices(self, refresh: bool = True) -> list[AudioDevice]:
        return [d for d in self.snapshot(refresh).devices if d.is_system_audio]

    def microphones(self, refresh: bool = True) -> list[AudioDevice]:
        return self.list_devices(DeviceKind.MICROPHONE, refresh)

    def default_system_device(self, refresh: bool = True) -> AudioDevice:
        monitors = self.list_devices(DeviceKind.SYSTEM_MONITOR, refresh)
        for d in monitors:
            if d.is_default and not d.follow_default:
                return d
        for d in monitors:
            if d.follow_default:
                return d
        raise DeviceNotFoundError(
            "No system audio output was found to record from. Make sure an output "
            "device (speakers, headphones or HDMI) is enabled in Settings › Sound."
        )

    def preferred_system_device(self, refresh: bool = True) -> AudioDevice:
        """For a new user: "Follow current output", so switching to headphones (Bluetooth, USB)
        keeps recording what is heard. Falls back to the current output's monitor."""
        monitors = self.list_devices(DeviceKind.SYSTEM_MONITOR, refresh)
        follow = next((d for d in monitors if d.follow_default), None)
        return follow or self.default_system_device(refresh=False)

    def default_microphone(self, refresh: bool = True) -> AudioDevice | None:
        mics = self.microphones(refresh)
        return next((d for d in mics if d.is_default), mics[0] if mics else None)

    def get(self, device_id: str, refresh: bool = True) -> AudioDevice:
        devices = self.snapshot(refresh).devices
        for d in devices:
            if d.id == device_id:
                return d
        available = ", ".join(d.label for d in devices) or "none"
        raise DeviceNotFoundError(
            "The selected audio device is not available. It may have been unplugged "
            "or turned off. Refresh the device list and pick another one.",
            detail=f"wanted {device_id!r}; available: {available}",
        )

    def is_available(self, device: AudioDevice) -> bool:
        try:
            ids = {d.id for d in self.refresh().devices}
        except AudioDeviceError:
            return False
        return device.id in ids

    # -- validation --------------------------------------------------------
    @staticmethod
    def require_system_device(device: AudioDevice) -> AudioDevice:
        if device.kind is DeviceKind.MICROPHONE:
            raise DeviceKindError(
                f"'{device.description}' is a microphone, not system audio. "
                "Choose a 'System audio' device to record what your computer plays."
            )
        return device

    @staticmethod
    def require_microphone(device: AudioDevice) -> AudioDevice:
        if device.kind is DeviceKind.SYSTEM_MONITOR:
            raise DeviceKindError(
                f"'{device.description}' is a system output monitor, not a microphone. "
                "Choose a 'Microphone' device for the microphone track."
            )
        return device

    def feedback_warnings(self, system: AudioDevice, mic: AudioDevice | None) -> list[str]:
        """Human-readable warnings about echo / double capture risks."""
        if mic is None:
            return []
        warnings: list[str] = []
        snap = self.snapshot()
        if snap.loopback_nodes:
            warnings.append(
                "A loopback device is active (" + ", ".join(snap.loopback_nodes) + "). If it "
                "routes your microphone to the speakers, your voice will be recorded twice."
            )
        if mic.kind is DeviceKind.VIRTUAL_SOURCE:
            warnings.append(
                f"'{mic.description}' is a virtual source; make sure it does not carry the "
                "system output, or the lecture audio will be recorded twice."
            )
        sink = system.sink_name or snap.default_sink
        sink_dev = next(
            (d for d in snap.devices if d.kind is DeviceKind.SYSTEM_MONITOR and d.sink_name == sink and not d.follow_default),
            None,
        )
        if sink_dev is not None and sink_dev.form_factor not in ("headphone", "headset") and sink_dev.api != "bluez5":
            warnings.append(
                "Audio is playing through speakers while the microphone is recording: the "
                "microphone will also pick up the lecture. Use headphones to avoid echo."
            )
        return warnings

    def capture_command(self, device: AudioDevice, *, client_name: str) -> list[str]:
        return self.backend.capture_command(device, client_name=client_name)
