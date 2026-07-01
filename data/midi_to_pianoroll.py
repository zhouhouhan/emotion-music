"""Convert MIDI files to pianoroll numpy arrays."""

import numpy as np
import pretty_midi

import config


def midi_to_pianoroll(midi_path: str, fs: int = None) -> np.ndarray:
    """Convert a MIDI file to a binary pianoroll (T, 128).

    Args:
        midi_path: Path to the .mid file.
        fs: Sampling frequency in Hz (frames per second).

    Returns:
        (T, 128) binary numpy array, or None if the file is empty/unusable.
    """
    fs = fs or config.FS
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception as e:
        print(f"  Skipping (parse error): {midi_path} — {e}")
        return None

    # Merge all non-drum piano/grand-piano instruments
    piano_rolls = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        # Program 0 = Acoustic Grand Piano, allow a few nearby programs
        if 0 <= inst.program <= 7:
            roll = inst.get_piano_roll(fs=fs)
            piano_rolls.append(roll)

    if not piano_rolls:
        print(f"  Skipping (no piano tracks): {midi_path}")
        return None

    # Sum all piano tracks and binarize
    roll = np.sum(piano_rolls, axis=0)
    roll = (roll > 0).astype(np.float32)

    # Transpose to (T, 128)
    roll = roll.T  # (128, T) -> (T, 128)

    if roll.shape[1] != 128:
        print(f"  Skipping (unexpected shape {roll.shape}): {midi_path}")
        return None

    total_notes = roll.sum()
    if total_notes < 10:
        print(f"  Skipping (too few notes: {int(total_notes)}): {midi_path}")
        return None

    return roll


def pianoroll_to_midi(
    pianoroll: np.ndarray,
    fs: int = None,
    velocity: int = None,
    program: int = 0,
) -> pretty_midi.PrettyMIDI:
    """Convert a binary pianoroll (T, 128) back to a PrettyMIDI object.

    Args:
        pianoroll: (T, 128) binary array.
        fs: Sampling frequency.
        velocity: MIDI velocity for all notes.
        program: MIDI program number (0 = acoustic grand piano).

    Returns:
        pretty_midi.PrettyMIDI object.
    """
    fs = fs or config.FS
    velocity = velocity or config.DEFAULT_VELOCITY

    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    instrument = pretty_midi.Instrument(program=program)

    T = pianoroll.shape[0]
    for pitch in range(128):
        note_on = False
        start_time = 0.0
        for t in range(T):
            is_active = pianoroll[t, pitch] > 0.5
            if is_active and not note_on:
                # Note starts
                note_on = True
                start_time = t / fs
            elif not is_active and note_on:
                # Note ends
                note_on = False
                end_time = t / fs
                note = pretty_midi.Note(
                    velocity=velocity,
                    pitch=pitch,
                    start=start_time,
                    end=end_time,
                )
                instrument.notes.append(note)
        # If note is still on at the end
        if note_on:
            end_time = T / fs
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start_time,
                end=end_time,
            )
            instrument.notes.append(note)

    pm.instruments.append(instrument)
    return pm
