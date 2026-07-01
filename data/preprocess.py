"""Preprocessing pipeline: download -> pianoroll -> slice -> label -> save .npz."""

import os
import numpy as np
from tqdm import tqdm

import config
from data.download_maestro import download_maestro
from data.midi_to_pianoroll import midi_to_pianoroll
from data.slice_segments import slice_pianoroll
from data.heuristic_labeler import label_segment_with_tempo


def preprocess(midi_files: list[str] = None, force_reprocess: bool = False):
    """Run the full preprocessing pipeline and save to .npz.

    Args:
        midi_files: List of MIDI paths. If None, downloads a subset.
        force_reprocess: If True, re-download and reprocess even if .npz exists.

    Returns:
        Path to the saved .npz file.
    """
    if os.path.exists(config.PREPROCESSED_DATA_PATH) and not force_reprocess:
        print(f"Preprocessed data already exists at {config.PREPROCESSED_DATA_PATH}")
        return config.PREPROCESSED_DATA_PATH

    if midi_files is None:
        midi_files = download_maestro()

    all_segments = []
    all_emotions = []
    all_valence = []
    all_arousal = []

    print(f"Processing {len(midi_files)} MIDI files...")
    for midi_path in tqdm(midi_files):
        roll = midi_to_pianoroll(midi_path)
        if roll is None:
            continue

        segments, _ = slice_pianoroll(roll)
        if not segments:
            continue

        for seg in segments:
            label = label_segment_with_tempo(seg, midi_path)

            # Skip very sparse segments (nearly silent)
            activity = seg.max(axis=1).sum() / seg.shape[0]
            if activity < 0.02:
                continue

            all_segments.append(seg)
            all_emotions.append(label["quadrant"])
            all_valence.append(label["valence"])
            all_arousal.append(label["arousal"])

    if not all_segments:
        raise RuntimeError("No valid segments produced. Check your MIDI files.")

    segments_arr = np.stack(all_segments, axis=0)
    emotions_arr = np.stack(all_emotions, axis=0)
    valence_arr = np.array(all_valence, dtype=np.float32)
    arousal_arr = np.array(all_arousal, dtype=np.float32)

    # Print label distribution
    label_map = {0: "Happy", 1: "Relaxed", 2: "Sad", 3: "Tense"}
    labels = emotions_arr.argmax(axis=1)
    print("\nEmotion label distribution:")
    for idx in range(4):
        count = (labels == idx).sum()
        pct = count / len(labels) * 100
        print(f"  {label_map[idx]}: {count} ({pct:.1f}%)")

    # Save
    os.makedirs(os.path.dirname(config.PREPROCESSED_DATA_PATH), exist_ok=True)
    np.savez_compressed(
        config.PREPROCESSED_DATA_PATH,
        segments=segments_arr,
        emotions=emotions_arr,
        valence=valence_arr,
        arousal=arousal_arr,
    )
    print(f"\nSaved {len(segments_arr)} segments to {config.PREPROCESSED_DATA_PATH}")
    return config.PREPROCESSED_DATA_PATH


if __name__ == "__main__":
    preprocess(force_reprocess=True)
