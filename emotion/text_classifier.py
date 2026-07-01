"""Text emotion classifier using HuggingFace transformers."""

import torch
from transformers import pipeline
import config


class TextEmotionClassifier:
    """Classifies text into 7 emotion categories using DistilRoBERTa."""

    def __init__(self, model_name: str = None):
        model_name = model_name or config.EMOTION_MODEL_NAME
        device = 0 if torch.cuda.is_available() else -1
        self._pipeline = pipeline(
            "text-classification",
            model=model_name,
            top_k=None,
            device=device,
        )

    def classify(self, text: str) -> dict[str, float]:
        """Return dict of emotion -> score, e.g. {'joy': 0.85, ...}."""
        if not text or not text.strip():
            return {"neutral": 1.0}
        result = self._pipeline(text)
        # result is a list of dicts: [{'label': 'joy', 'score': 0.96}, ...]
        if isinstance(result, list) and isinstance(result[0], dict):
            return {item["label"]: item["score"] for item in result}
        # Fallback for different output format
        return {item["label"]: item["score"] for item in result[0]}

    def dominant_emotion(self, text: str) -> str:
        """Return the emotion label with the highest score."""
        scores = self.classify(text)
        return max(scores, key=scores.get)


# Singleton instance (cached by Streamlit)
_classifier_instance = None


def get_classifier():
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = TextEmotionClassifier()
    return _classifier_instance
