"""PyTorch Dataset for emotion-labeled MIDI segments."""

import numpy as np
import torch
from torch.utils.data import Dataset
import config


class EmotionMIDIDataset(Dataset):
    """Dataset for emotion-conditioned next-frame prediction.

    Each item: (input_frames, target_frames, emotion_vector)
    - input_frames: first (seq_len-1) frames
    - target_frames: last (seq_len-1) frames shifted by 1 (next frame prediction)
    - emotion_vector: (4,) one-hot quadrant label
    """

    def __init__(self, npz_path: str = None, split: str = "train", train_split: float = None):
        npz_path = npz_path or config.PREPROCESSED_DATA_PATH
        train_split = train_split or config.TRAIN_SPLIT

        data = np.load(npz_path)
        segments = data["segments"]  # (N, seq_len, 128)
        emotions = data["emotions"]  # (N, 4)

        # Shuffle and split
        n = len(segments)
        indices = np.random.RandomState(42).permutation(n)
        split_idx = int(n * train_split)

        if split == "train":
            idx = indices[:split_idx]
        else:
            idx = indices[split_idx:]

        self.segments = torch.FloatTensor(segments[idx])
        self.emotions = torch.FloatTensor(emotions[idx])

    def __getitem__(self, idx):
        seq = self.segments[idx]  # (seq_len, 128)
        emotion = self.emotions[idx]  # (4,)
        # Input: frames [0..seq_len-2], target: frames [1..seq_len-1]
        return seq[:-1], seq[1:], emotion

    def __len__(self):
        return len(self.segments)


def compute_class_weights(npz_path: str = None) -> torch.FloatTensor:
    """Compute balanced class weights for each pitch (pos_weight for BCE)."""
    npz_path = npz_path or config.PREPROCESSED_DATA_PATH
    data = np.load(npz_path)
    segments = data["segments"]
    # Fraction of ON frames per pitch
    pos_ratio = segments.mean(axis=(0, 1))  # (128,)
    # Avoid division by zero
    pos_ratio = np.clip(pos_ratio, 1e-6, 1 - 1e-6)
    neg_ratio = 1 - pos_ratio
    # pos_weight = neg / pos, so rare notes get higher weight
    pos_weight = torch.FloatTensor(neg_ratio / pos_ratio)
    return pos_weight
