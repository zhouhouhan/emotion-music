"""MIDI-to-audio synthesis using pretty_midi (with optional FluidSynth fallback)."""

import io
import os
import numpy as np
import pretty_midi
from scipy.io import wavfile
import config


def midi_to_wav(midi_data: pretty_midi.PrettyMIDI, sample_rate: int = None) -> bytes:
    """Convert PrettyMIDI to WAV bytes.

    Uses pretty_midi's built-in synthesizer (sine-wave based).
    Falls back gracefully on any synthesis error.

    Args:
        midi_data: PrettyMIDI object.
        sample_rate: Output sample rate.

    Returns:
        WAV file contents as bytes, or empty bytes on failure.
    """
    sample_rate = sample_rate or config.SAMPLE_RATE

    try:
        audio = midi_data.synthesize(fs=sample_rate)
    except Exception as e:
        print(f"Synthesis error: {e}")
        return b""

    if len(audio) == 0:
        return b""

    # Normalize to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.95

    # Convert to 16-bit PCM
    audio_int16 = (audio * 32767).astype(np.int16)

    # Write WAV to bytes buffer
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, audio_int16)
    return buf.getvalue()


def midi_to_bytes(midi_data: pretty_midi.PrettyMIDI) -> bytes:
    """Serialize PrettyMIDI to MIDI file bytes."""
    buf = io.BytesIO()
    midi_data.write(buf)
    return buf.getvalue()


def has_soundfont() -> bool:
    """Check if a SoundFont file is available."""
    return os.path.exists(config.SOUNDFONT_PATH)
