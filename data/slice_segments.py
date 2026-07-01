"""Slice pianoroll arrays into fixed-length overlapping segments."""

import numpy as np
import config


def slice_pianoroll(roll: np.ndarray, segment_length: int = None, hop_length: int = None):
    """Slice a pianoroll (T, 128) into overlapping segments.

    Args:
        roll: (T, 128) pianoroll array.
        segment_length: Number of frames per segment.
        hop_length: Stride between consecutive segments.

    Returns:
        segments: list of (segment_length, 128) arrays.
        segment_info: list of (start_frame, end_frame) tuples.
    """
    segment_length = segment_length or config.SEGMENT_LENGTH
    hop_length = hop_length or config.HOP_LENGTH

    T = roll.shape[0]
    segments = []
    info = []

    if T < segment_length:
        return [], []

    for start in range(0, T - segment_length + 1, hop_length):
        end = start + segment_length
        seg = roll[start:end]
        segments.append(seg)
        info.append((start, end))

    return segments, info
