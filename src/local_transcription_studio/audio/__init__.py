"""Audio discovery, capture and recording.

Internal format everywhere: signed 16-bit little-endian PCM, mono, 16 kHz.
PipeWire / PulseAudio do the (single) resampling from the device rate, so the
application never resamples.
"""

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH = 2  # bytes, s16le
BLOCK_MS = 100
BLOCK_SAMPLES = SAMPLE_RATE * BLOCK_MS // 1000  # 1600
BLOCK_BYTES = BLOCK_SAMPLES * SAMPLE_WIDTH  # 3200
