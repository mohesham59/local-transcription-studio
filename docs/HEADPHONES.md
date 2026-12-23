# Recording while listening on headphones

The app records the sound going **to** an output device: that output's *monitor*, as PipeWire or PulseAudio calls it. It never records the microphone in **System audio only** mode, and you never need to enable a microphone to record a lecture.

## How outputs are handled

| Output | What the app sees | What to choose |
|---|---|---|
| Laptop speakers | built-in output, port "Speakers" | Follow current output, or the built-in output |
| Wired headphones in the laptop's jack | the **same** built-in output, port "Headphones" | either: the same monitor records both ports |
| Bluetooth headphones | a separate output, shown as "(Bluetooth)" | Follow current output, or that headset |
| USB headset | a separate output, shown as "(USB)" | Follow current output, or that headset |

- **Follow current output** (the default for a new set-up) records whichever output Ubuntu plays to. On PipeWire, WirePlumber moves the recording to the new default output by itself (its `follow` policy is on in Ubuntu 24.04's defaults). On PulseAudio (not tested here), the app does not rely on the recording moving: if the output changes, it tells you to stop and start again.
- **A specific output** is only ever that output: it is never switched for you, and never falls back to the microphone (`node.dont-reconnect`).
- The app opens **one** capture stream per source. The output check during recording reads the device list (`pw-dump` or `pactl`, every 2 s) and opens no audio stream.

What the app shows:

- **Record tab, before you start:** "Sound plays on" (Ubuntu's current output, with its port and connection type) and "Recording" (the chosen source). If you hear one output but another one is chosen, it warns you before you start.
- **While recording, under the level meter:** "Sound plays on" and "Recording". A warning appears in either of these cases:
  - the output you hear is not the one being recorded;
  - the recorded output disappears (unplugged, turned off, out of range).
- **No output monitor at all:** "there is no system audio to record". `lts devices` and `./start.sh --check` show the same information in a terminal.

## What was tested (23 Dec 2026)

Machine: Ubuntu 24.04, PipeWire 1.0.5, WirePlumber 0.4.17, Ryzen 7 4800H laptop.

| Device | Tested | Result |
|---|---|---|
| Built-in speakers (Family 17h/19h HD Audio, port "Speakers") | yes | Detected as "· Speakers (built-in)". A 5 s recording gave 1 capture stream, linked only to the output's monitor (FL/FR), with no microphone link. |
| Bluetooth: realme Buds T01 (port "Headset") | yes | Detected as "realme Buds T01 · Headset (Bluetooth)", the default output. A 124 s recording with **Follow current output** gave 1 capture stream linked only to the buds' monitor. The lecture was captured at −17 to −20 dB RMS while it played; pauses read about −90 dB. No microphone was opened. |
| Bluetooth: a GUI recording with the **built-in output chosen** while sound played on the buds | yes (the user's own recording) | The Record tab showed "⚠ Your sound plays on realme Buds T01 … but … Speakers (built-in) is selected: what you hear would not be recorded". |
| Switching outputs **during** a recording (speakers ↔ Bluetooth) | **no** | Output stayed on the buds for the whole test. Covered by unit tests only, with simulated device lists. |
| Wired headphones | **no** | The jack reported "Headphones: not available" (nothing plugged in). |
| USB headset | **no** | None was connected. |
| PulseAudio (without PipeWire) | **no** | `pactl`/`parec` are not installed on this machine. Covered by unit tests with recorded `pactl` output. |
| soundcore R60i NC (Bluetooth) | **no** | Paired but not connected. |

Only the "yes" rows are claimed to work. To repeat a live test yourself:

```bash
~/Desktop/STT/.venv/bin/lts devices
```

## Known limitations

- The warning about microphone echo in **System audio + Microphone** mode judges by the *chosen* output. If speakers are chosen but you listen on headphones, the warning still appears, even though the microphone hears no lecture. The mismatch warning above it is the real problem in that case.
- A Bluetooth headset that switches to the "Headset" (HFP) profile for its microphone plays lower-quality audio. The app records what is played, so the recording is lower quality too.
