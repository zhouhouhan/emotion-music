"""Generation pipeline: text -> emotion -> music.

Fallback generator uses music theory rules to create distinctive
sounding music for each of the 7 emotions (joy, surprise, neutral,
sadness, fear, anger, disgust).
"""

import os
import random
import numpy as np
import torch

import config
from model.lstm_model import EmotionLSTM
from data.midi_to_pianoroll import pianoroll_to_midi
from emotion.emotion_mapping import emotion_scores_to_label, emotion_scores_to_quadrant

import pretty_midi

# ─── Music theory constants ──────────────────────────────────────────

CHORD_TYPES = {
    'M':    [0, 4, 7],
    'm':    [0, 3, 7],
    'dim':  [0, 3, 6],
    'aug':  [0, 4, 8],
    '7':    [0, 4, 7, 10],
    'm7':   [0, 3, 7, 10],
    'maj7': [0, 4, 7, 11],
    'dim7': [0, 3, 6, 9],
    'sus4': [0, 5, 7],
    'mMaj7':[0, 3, 7, 11],
}

# Musical parameters per emotion label
# Each emotion gets unique: scale, tempo, chord voicing, articulation
# (root_offset, chord_type, beats) or ('rest', beats)
EMOTION_MUSIC = {

    # ── Joy ──────────────────────────────────────────────────────────
    # Fast, bright major key, bouncy rhythm, wide range
    'joy': {
        'bpm': 132,
        'key_root': 60,  # C
        'key_type': 'major',
        'scale': [0, 2, 4, 5, 7, 9, 11],
        'vel_range': (60, 95),
        'melody_vel_range': (70, 100),
        'density': 0.65,
        'note_length': 0.2,
        'octave_range': (1, 3),
        'chord_progression': [
            (0, 'M', 2),  (7, 'M', 2),  (9, 'm', 2),  (5, 'M', 2),
            (4, 'm', 2),  (0, 'M', 2),  (7, 'M', 2),  (0, 'maj7', 2),
        ],
        'melody_intervals': [
            [0, 2, 4, 7, 9, 7, 4, 2],
            [7, 9, 11, 12, 11, 9, 7, 5],
            [0, 4, 7, 4, 0, 4, 7, 9],
            [9, 7, 9, 11, 7, 4, 2, 0],
            [0, 7, 11, 7, 0, 4, 7, 9],
        ],
        'arpeggio_style': 'ascending',
        'staccato': 0.3,
    },

    # ── Surprise ─────────────────────────────────────────────────────
    # Erratic, wide leaps, sudden dynamic changes, syncopated
    'surprise': {
        'bpm': 108,
        'key_root': 60,
        'key_type': 'major',
        'scale': [0, 2, 4, 5, 7, 8, 11],  # with chromatic neighbor
        'vel_range': (40, 100),
        'melody_vel_range': (50, 110),
        'density': 0.45,
        'note_length': 0.25,
        'octave_range': (0, 3),
        'chord_progression': [
            (0, 'aug', 3), (4, 'm', 1), (5, 'M', 3), (7, 'sus4', 1),
            (9, 'dim', 2), (0, 'M', 2), (2, 'aug', 2), (5, 'M', 2),
        ],
        'melody_intervals': [
            [0, 12, 7, 4, 11, 7, 0, 12],
            [7, 0, 14, 7, 5, 12, 4, 0],
            [12, 4, 0, 7, 14, 5, 12, 0],
        ],
        'arpeggio_style': 'random',
        'staccato': 0.5,
    },

    # ── Neutral ──────────────────────────────────────────────────────
    # Calm, moderate, simple triads, minimal ornamentation
    'neutral': {
        'bpm': 80,
        'key_root': 60,
        'key_type': 'major',
        'scale': [0, 2, 4, 5, 7, 9, 11],
        'vel_range': (50, 70),
        'melody_vel_range': (55, 75),
        'density': 0.3,
        'note_length': 0.5,
        'octave_range': (0, 1),
        'chord_progression': [
            (0, 'M', 4),  (5, 'M', 4),  (7, 'm', 4),  (0, 'M', 4),
        ],
        'melody_intervals': [
            [0, 4, 7, 4],
            [7, 4, 0, 4],
            [0, 7, 0, 7],
        ],
        'arpeggio_style': 'simple',
        'staccato': 0.0,
    },

    # ── Sadness ──────────────────────────────────────────────────────
    # Slow, minor key, low register, descending patterns, sparse
    'sadness': {
        'bpm': 56,
        'key_root': 57,  # A
        'key_type': 'minor',
        'scale': [0, 2, 3, 5, 7, 8, 10],
        'vel_range': (30, 55),
        'melody_vel_range': (40, 65),
        'density': 0.2,
        'note_length': 0.75,
        'octave_range': (0, 1),
        'chord_progression': [
            (9, 'm', 4),  (5, 'M', 2),  (7, 'M', 2),  (4, 'm', 4),
            (2, 'dim', 2), (4, 'm7', 2), (7, 'M', 2),  (9, 'm', 4),
        ],
        'melody_intervals': [
            [0, -3, 0, 3, 7, 3, 0, -3],
            [7, 3, 0, -2, 0, 3, 7, 5],
            [10, 7, 3, 0, -3, 0, 3, 0],
            [0, 5, 3, 7, 5, 8, 7, 5],
        ],
        'arpeggio_style': 'descending',
        'staccato': 0.0,
    },

    # ── Fear ─────────────────────────────────────────────────────────
    # Dissonant, trembling, high register, unstable, unpredictable rests
    'fear': {
        'bpm': 100,
        'key_root': 60,
        'key_type': 'diminished',
        'scale': [0, 3, 6, 8, 10],
        'vel_range': (45, 85),
        'melody_vel_range': (50, 90),
        'density': 0.35,
        'note_length': 0.2,
        'octave_range': (1, 3),
        'chord_progression': [
            (0, 'dim', 2), (6, 'dim', 2), (3, 'dim', 2), (9, 'dim', 2),
            (0, 'dim7', 3), (4, 'dim', 1), (7, 'dim', 2), (1, 'dim7', 2),
        ],
        'melody_intervals': [
            [0, 6, 3, 8, 6, 10, 6, 3],
            [6, 0, 9, 3, 11, 6, 3, 8],
            [3, 8, 3, 10, 3, 6, 0, 6],
        ],
        'arpeggio_style': 'tremolo',
        'staccato': 0.6,
    },

    # ── Anger ────────────────────────────────────────────────────────
    # Powerful, loud, low/mid register, aggressive, driving rhythm
    'anger': {
        'bpm': 140,
        'key_root': 47,  # B2
        'key_type': 'minor',
        'scale': [0, 2, 3, 5, 7, 8, 10],
        'vel_range': (70, 110),
        'melody_vel_range': (80, 115),
        'density': 0.75,
        'note_length': 0.15,
        'octave_range': (0, 2),
        'chord_progression': [
            (0, 'm', 2),  (5, 'm', 2),  (0, 'm', 2),  (5, 'm', 2),
            (9, 'm', 2),  (4, 'M', 2),  (7, 'm', 2),  (4, 'm', 2),
        ],
        'melody_intervals': [
            [0, 3, 7, 3, 0, 3, 7, 3],
            [7, 10, 7, 3, 0, 7, 10, 7],
            [0, 5, 8, 5, 0, 5, 8, 5],
            [10, 7, 10, 7, 3, 0, 3, 7],
        ],
        'arpeggio_style': 'power',
        'staccato': 0.7,
    },

    # ── Disgust ──────────────────────────────────────────────────────
    # Clashing, chromatic, irregular rhythms, unresolved
    'disgust': {
        'bpm': 76,
        'key_root': 60,
        'key_type': 'chromatic',
        'scale': [0, 1, 3, 4, 6, 7, 9, 10],  # octatonic / half-whole
        'vel_range': (50, 90),
        'melody_vel_range': (55, 95),
        'density': 0.4,
        'note_length': 0.3,
        'octave_range': (0, 2),
        'chord_progression': [
            (0, 'dim', 3), (4, 'm7b5', 1), (7, 'dim', 2), (11, 'aug', 2),
            (3, 'dim7', 2), (9, 'dim', 2), (2, 'm', 1), (6, 'dim7', 3),
        ],
        'melody_intervals': [
            [0, 1, 6, 7, 4, 3, 9, 10],
            [7, 6, 10, 9, 3, 1, 0, 4],
            [1, 0, 7, 6, 10, 9, 3, 1],
        ],
        'arpeggio_style': 'erratic',
        'staccato': 0.5,
    },
}

# Extend chord types for m7b5
CHORD_TYPES['m7b5'] = [0, 3, 6, 10]


def _pick_chord_notes(root: int, chord_type: str, inversion: int = 0) -> list[int]:
    """Get MIDI pitches for a chord voicing."""
    intervals = CHORD_TYPES.get(chord_type, CHORD_TYPES['M'])
    notes = [root + i for i in intervals]
    for _ in range(inversion):
        notes = notes[1:] + [notes[0] + 12]
    return notes


def _scale_degree_to_pitch(root: int, degree: int, octave_offset: int = 0) -> int:
    """Convert scale degree relative to root to MIDI pitch."""
    return root + degree + octave_offset * 12


def _fallback_generate(emotion_label: str, n_steps: int, temperature: float = 1.0) -> pretty_midi.PrettyMIDI:
    """Generate music using music theory rules for the given emotion.

    Supports all 7 emotions: joy, surprise, neutral, sadness, fear, anger, disgust.
    Each has unique chord progressions, scales, tempos, and articulation.
    """
    label = emotion_label.lower() if emotion_label.lower() in EMOTION_MUSIC else 'neutral'
    params = EMOTION_MUSIC[label]
    fs = config.FS

    bpm = params['bpm']
    beats_per_second = bpm / 60.0
    seconds_per_beat = 1.0 / beats_per_second
    total_seconds = n_steps / fs
    total_beats = total_seconds * beats_per_second

    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)

    chord_prog = params['chord_progression']
    prog_beats = sum(beats for _, _, beats in chord_prog)
    repeats = max(1, int(np.ceil(total_beats / prog_beats))) + 1  # +1 for safety

    chord_inst = pretty_midi.Instrument(program=0)
    melody_inst = pretty_midi.Instrument(program=0)

    # Velocity
    chord_vel_min, chord_vel_max = params['vel_range']
    melody_vel_min, melody_vel_max = params['melody_vel_range']

    # Temperature affects velocity range
    chord_vel_min = max(20, int(chord_vel_min - (temperature - 1.0) * 20))
    chord_vel_max = min(127, int(chord_vel_max + (temperature - 1.0) * 20))
    melody_vel_min = max(20, int(melody_vel_min - (temperature - 1.0) * 20))
    melody_vel_max = min(127, int(melody_vel_max + (temperature - 1.0) * 20))

    scale = params['scale']
    root = params['key_root']
    octave_range = params['octave_range']
    density = params['density']
    note_length_beats = params['note_length']
    intervals_pool = params['melody_intervals']
    arpeggio = params['arpeggio_style']
    staccato_amt = params['staccato']

    current_beat = 0.0

    for rep in range(repeats):
        for item in chord_prog:
            if current_beat >= total_beats:
                break

            if item[0] == 'rest':
                _, beats = item
                current_beat += beats
                continue

            root_offset, chord_type, beats = item

            beat_duration = beats
            if current_beat + beat_duration > total_beats:
                beat_duration = total_beats - current_beat
            if beat_duration <= 0:
                break

            start_time = current_beat * seconds_per_beat
            end_time = (current_beat + beat_duration) * seconds_per_beat

            chord_root = root + root_offset

            # Chord voicing
            inversion = (rep + int(current_beat) % 4) % 3
            chord_notes = _pick_chord_notes(chord_root, chord_type, inversion)

            chord_vel = random.randint(chord_vel_min, chord_vel_max)

            # Write chord notes
            # For anger/power style, chord notes are shorter and punchy
            if arpeggio == 'power':
                # Short, punched chords
                chord_dur = max(0.08, beat_duration * seconds_per_beat * 0.4 - 0.05)
                for pitch in chord_notes:
                    chord_end = start_time + chord_dur
                    note = pretty_midi.Note(velocity=chord_vel, pitch=pitch,
                                            start=start_time, end=chord_end)
                    chord_inst.notes.append(note)
            elif arpeggio == 'tremolo':
                # Rapid chord repetitions for fear
                tremolo_notes = max(2, int(beat_duration * 2))
                for ti in range(tremolo_notes):
                    t_start = start_time + (ti / tremolo_notes) * (end_time - start_time)
                    t_end = t_start + (end_time - start_time) / tremolo_notes * 0.4
                    for pitch in chord_notes:
                        note = pretty_midi.Note(
                            velocity=max(20, chord_vel - random.randint(0, 20)),
                            pitch=pitch, start=t_start, end=t_end)
                        chord_inst.notes.append(note)
            else:
                # Sustained chords (default)
                for pitch in chord_notes:
                    note = pretty_midi.Note(velocity=chord_vel, pitch=pitch,
                                            start=start_time, end=end_time)
                    chord_inst.notes.append(note)

            # ── Melody ──────────────────────────────────────────────
            pattern = random.choice(intervals_pool)

            # Temperature affects note density and length
            if temperature > 1.2:
                effective_note_length = note_length_beats * 0.3
                effective_density = min(density * 1.6, 0.95)
            elif temperature < 0.7:
                effective_note_length = note_length_beats * 2.0
                effective_density = density * 0.3
            else:
                t_scale = temperature - 1.0
                effective_note_length = note_length_beats * (1.0 - t_scale * 0.8)
                effective_density = density * (1.0 + t_scale * 0.8)

            max_notes = max(1, int(beat_duration / effective_note_length))

            min_note_duration = 0.05  # 50ms minimum
            for ni in range(max_notes):
                if random.random() > effective_density:
                    continue

                seg_duration = (end_time - start_time) / max_notes
                melody_start = start_time + ni * seg_duration

                # Make sure we don't go past chord end
                if melody_start >= end_time - min_note_duration:
                    break

                # Staccato: notes shorter than the full slot
                if staccato_amt > 0 and random.random() < staccato_amt:
                    raw_end = melody_start + seg_duration * random.uniform(0.2, 0.5)
                else:
                    raw_end = melody_start + seg_duration * 0.7

                melody_end = min(max(raw_end, melody_start + min_note_duration), end_time)

                # Temperature swing
                if temperature > 1.0 and random.random() < (temperature - 1.0) * 0.4:
                    swing = random.uniform(-0.04, 0.04) * temperature
                    melody_start = max(melody_start + swing, 0.0)

                deg = pattern[ni % len(pattern)]
                oct_off = octave_range[0] + (ni // len(pattern)) % (octave_range[1] - octave_range[0] + 1)
                pitch = _scale_degree_to_pitch(root, deg, oct_off)
                pitch = max(21, min(108, pitch))

                melody_vel = random.randint(melody_vel_min, melody_vel_max)

                # Safety: ensure start < end
                if melody_end - melody_start <= 0.001:
                    continue

                note = pretty_midi.Note(
                    velocity=melody_vel, pitch=pitch,
                    start=melody_start, end=melody_end)
                melody_inst.notes.append(note)

            current_beat += beat_duration

        if current_beat >= total_beats:
            break

    # Remove empty instruments
    if chord_inst.notes:
        pm.instruments.append(chord_inst)
    if melody_inst.notes:
        pm.instruments.append(melody_inst)
    return pm


# ─── Model loading & LSTM generation ────────────────────────────────

def load_model(model_path: str = None, device: torch.device = None) -> EmotionLSTM:
    model_path = model_path or config.MODEL_CHECKPOINT_PATH
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.exists(model_path):
        return None
    model = EmotionLSTM()
    state = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def generate_from_text(
    text: str,
    model: EmotionLSTM = None,
    temperature: float = None,
    n_steps: int = None,
    device: torch.device = None,
):
    """Full generation pipeline: text -> emotion vector -> MIDI."""
    temperature = temperature or config.DEFAULT_TEMPERATURE
    n_steps = n_steps or config.MAX_GEN_STEPS
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from emotion.text_classifier import get_classifier
    classifier = get_classifier()
    scores = classifier.classify(text)

    # Use the 7-label mapping for the music theory generator
    emotion_label = emotion_scores_to_label(scores)
    # Also compute quadrant vector for LSTM compatibility
    quad_vec, _ = emotion_scores_to_quadrant(scores)

    print(f"Detected emotion: {emotion_label} (scores: {scores})")

    if model is not None:
        emotion_tensor = torch.FloatTensor(quad_vec).unsqueeze(0).to(device)
        seed_tensor = torch.zeros(1, config.SEGMENT_LENGTH, config.N_PITCHES, device=device)
        pianoroll = model.generate(
            emotion=emotion_tensor, seed=seed_tensor,
            n_steps=n_steps, temperature=temperature,
        )
        pianoroll = pianoroll.squeeze(0).cpu().numpy()
        midi = pianoroll_to_midi(pianoroll)
    else:
        print("No trained model found, using music theory generator.")
        midi = _fallback_generate(emotion_label, n_steps, temperature)

    return midi, emotion_label


def generate_midi_from_text(
    text: str,
    temperature: float = None,
    duration_seconds: float = 6.0,
):
    """High-level API: text -> MIDI file."""
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(device=device)
        n_steps = int(duration_seconds * config.FS)
        midi, label = generate_from_text(
            text=text, model=model,
            temperature=temperature, n_steps=n_steps, device=device,
        )
        return midi, label
    except Exception as e:
        print(f"Generation error: {e}")
        import traceback
        traceback.print_exc()
        return None, "neutral"
