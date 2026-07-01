"""Map text classifier emotions to generation labels.

Direct 1:1 mapping from classifier emotions (7 categories) to
generation labels, each with distinct musical characteristics.
"""

import numpy as np

# Direct mapping: each classifier emotion gets its own label
EMOTION_LABEL_MAP = {
    "joy": "joy",
    "surprise": "surprise",
    "neutral": "neutral",
    "sadness": "sadness",
    "fear": "fear",
    "anger": "anger",
    "disgust": "disgust",
}

# Display labels (capitalized for UI)
DISPLAY_LABELS = {
    "joy": "Joy",
    "surprise": "Surprise",
    "neutral": "Neutral",
    "sadness": "Sadness",
    "fear": "Fear",
    "anger": "Anger",
    "disgust": "Disgust",
}

# Emoji for UI
EMOJI_MAP = {
    "joy": "😊",
    "surprise": "😮",
    "neutral": "😐",
    "sadness": "😢",
    "fear": "😰",
    "anger": "😠",
    "disgust": "🤢",
}

# Colors for UI
COLOR_MAP = {
    "joy": "#4CAF50",
    "surprise": "#FF9800",
    "neutral": "#9E9E9E",
    "sadness": "#5C6BC0",
    "fear": "#7B1FA2",
    "anger": "#F44336",
    "disgust": "#8D6E63",
}


def emotion_scores_to_label(scores: dict[str, float]) -> str:
    """Return the generation label for the dominant detected emotion.

    Uses winner-takes-all on raw classifier scores so each
    of the 7 emotions maps to its own distinct musical style.
    """
    if not scores:
        return "neutral"
    dominant = max(scores, key=scores.get)
    return EMOTION_LABEL_MAP.get(dominant, "neutral")


def emotion_scores_to_quadrant(scores: dict[str, float]) -> tuple[np.ndarray, str]:
    """Legacy: convert emotion scores to VA quadrant.

    Kept for LSTM model compatibility (which uses 4-dim one-hot).
    For the music theory generator, use emotion_scores_to_label() instead.
    """
    if not scores:
        onehot = np.zeros(4, dtype=np.float32)
        onehot[1] = 1.0
        return onehot, "Relaxed"

    dominant = max(scores, key=scores.get)

    # Quadrant mapping: 0=Happy, 1=Relaxed, 2=Sad, 3=Tense
    quadrant_map = {
        "joy": (0, "Happy"),
        "surprise": (0, "Happy"),
        "neutral": (1, "Relaxed"),
        "sadness": (2, "Sad"),
        "fear": (3, "Tense"),
        "anger": (3, "Tense"),
        "disgust": (3, "Tense"),
    }
    q_idx, label = quadrant_map.get(dominant, (1, "Relaxed"))
    onehot = np.zeros(4, dtype=np.float32)
    onehot[q_idx] = 1.0
    return onehot, label


def emotion_scores_to_va(scores: dict[str, float]) -> tuple[float, float]:
    """Convert emotion scores to continuous Valence-Arousal coordinates."""
    va_map = {
        "joy": (0.8, 0.8),
        "surprise": (0.6, 0.7),
        "neutral": (0.6, 0.3),
        "sadness": (0.2, 0.2),
        "fear": (0.2, 0.8),
        "anger": (0.1, 0.9),
        "disgust": (0.3, 0.7),
    }
    valence = 0.0
    arousal = 0.0
    total_weight = 0.0

    for emotion, score in scores.items():
        if emotion in va_map:
            v, a = va_map[emotion]
            valence += v * score
            arousal += a * score
            total_weight += score

    if total_weight == 0:
        return 0.5, 0.3
    return valence / total_weight, arousal / total_weight
