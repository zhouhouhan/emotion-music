"""Heuristic emotion labeling for MIDI segments using Valence-Arousal."""

import numpy as np
import pretty_midi
import config

# Major and minor scale templates (12 pitch classes)
MAJOR_TEMPLATE = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1], dtype=np.float32)
MINOR_TEMPLATE = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float32)

# Quadrant definitions
# High valence (>0.5), high arousal (>0.5) -> Happy
# High valence (>0.5), low arousal (<=0.5) -> Relaxed
# Low valence (<=0.5), low arousal (<=0.5) -> Sad
# Low valence (<=0.5), high arousal (>0.5) -> Tense
QUADRANT_MAP = {
    (True, True): 0,    # Happy
    (True, False): 1,   # Relaxed
    (False, False): 2,  # Sad
    (False, True): 3,   # Tense
}


def _compute_tempo_arousal(segment: np.ndarray, fs: int) -> float:
    """Estimate arousal from note density / event rate."""
    # Fraction of frames with any note ON
    frame_activity = segment.max(axis=1)  # (T,)
    if frame_activity.sum() < 1:
        return 0.3  # default for silent segments
    # Note onset detection: count transitions 0->1
    onsets = np.diff(frame_activity, prepend=0) > 0
    onset_rate = onsets.sum() / (len(segment) / fs)  # onsets per second
    # Map to [0, 1]: typical max onset rate ~10/s
    arousal = min(onset_rate / 10.0, 1.0)
    return arousal


def _compute_density_arousal(segment: np.ndarray) -> float:
    """Fraction of frames with any note on."""
    frame_activity = segment.max(axis=1)
    active_frames = frame_activity.sum()
    return float(active_frames / max(len(segment), 1))


def _compute_mode_valence(segment: np.ndarray) -> float:
    """Estimate valence from pitch-class distribution vs major/minor templates."""
    # Build pitch-class histogram
    histogram = np.zeros(12, dtype=np.float32)
    for t in range(segment.shape[0]):
        active_pitches = np.where(segment[t] > 0.5)[0]
        for p in active_pitches:
            histogram[p % 12] += 1

    total = histogram.sum()
    if total < 1:
        return 0.5  # neutral for silent segments

    histogram = histogram / total

    # Correlate with major and minor templates
    corr_major = np.dot(histogram, MAJOR_TEMPLATE)
    corr_minor = np.dot(histogram, MINOR_TEMPLATE)

    # Normalize to [0, 1]
    valence = (corr_major - corr_minor + 1.0) / 2.0
    valence = np.clip(valence, 0.0, 1.0)
    return float(valence)


def _estimate_tempo_from_midi(midi_path: str, fs: int) -> float:
    """Try to get BPM from MIDI tempo changes."""
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
        if pm.get_tempo_changes()[1].size > 0:
            bpm = float(pm.get_tempo_changes()[1][0])
            # Map BPM to arousal: 60 BPM = 0.2, 180 BPM = 1.0
            return np.clip((bpm - 40) / 140.0, 0.0, 1.0)
    except Exception:
        pass
    return 0.5


def label_segment(segment: np.ndarray, midi_path: str = "", fs: int = None) -> dict:
    """Compute emotion labels for a pianoroll segment.

    Returns:
        dict with keys: 'valence', 'arousal', 'quadrant' (one-hot 4-dim),
        'quadrant_label' (str), 'confidence' (float).
    """
    fs = fs or config.FS

    # Arousal: blend of tempo and density
    tempo_arousal = _compute_tempo_arousal(segment, fs)
    density_arousal = _compute_density_arousal(segment)
    arousal = 0.5 * tempo_arousal + 0.5 * density_arousal
    arousal = np.clip(arousal, 0.0, 1.0)

    # Valence: mode detection
    valence = _compute_mode_valence(segment)

    # Quadrant assignment
    high_valence = valence > 0.5
    high_arousal = arousal > 0.5
    quadrant_idx = QUADRANT_MAP.get((high_valence, high_arousal), 1)

    quadrant_onehot = np.zeros(4, dtype=np.float32)
    quadrant_onehot[quadrant_idx] = 1.0

    label_map = {0: "Happy", 1: "Relaxed", 2: "Sad", 3: "Tense"}
    quadrant_label = label_map[quadrant_idx]

    # Confidence: how far from the decision boundary
    dist_to_boundary = min(abs(valence - 0.5), abs(arousal - 0.5)) * 2
    confidence = float(np.clip(dist_to_boundary, 0.0, 1.0))

    return {
        "valence": float(valence),
        "arousal": float(arousal),
        "quadrant": quadrant_onehot,
        "quadrant_label": quadrant_label,
        "quadrant_idx": quadrant_idx,
        "confidence": confidence,
    }


def label_segment_with_tempo(segment: np.ndarray, midi_path: str = "", fs: int = None) -> dict:
    """Like label_segment but also uses MIDI file tempo for better arousal estimation."""
    fs = fs or config.FS
    result = label_segment(segment, midi_path, fs)

    # If we have the MIDI path, blend with file-level tempo arousal
    if midi_path:
        midi_arousal = _estimate_tempo_from_midi(midi_path, fs)
        result["arousal"] = 0.5 * result["arousal"] + 0.5 * midi_arousal
        result["arousal"] = np.clip(result["arousal"], 0.0, 1.0)

    # Recompute quadrant after tempo adjustment
    high_valence = result["valence"] > 0.5
    high_arousal = result["arousal"] > 0.5
    quadrant_idx = QUADRANT_MAP.get((high_valence, high_arousal), 1)
    quadrant_onehot = np.zeros(4, dtype=np.float32)
    quadrant_onehot[quadrant_idx] = 1.0
    label_map = {0: "Happy", 1: "Relaxed", 2: "Sad", 3: "Tense"}
    result["quadrant"] = quadrant_onehot
    result["quadrant_label"] = label_map[quadrant_idx]
    result["quadrant_idx"] = quadrant_idx

    return result
