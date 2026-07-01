"""Emotion Music Generator — Streamlit Web App.

Full English UI for text-to-music generation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import numpy as np
import pandas as pd

from emotion.text_classifier import get_classifier
from emotion.emotion_mapping import (
    emotion_scores_to_label,
    emotion_scores_to_quadrant,
    emotion_scores_to_va,
    EMOJI_MAP,
    DISPLAY_LABELS,
    COLOR_MAP,
)
from model.generate import load_model, generate_from_text
from audio.midi_to_wav import midi_to_wav, midi_to_bytes

import config

# ─── Page config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Music Generator",
    page_icon="🎵",
    layout="centered",
)

# ─── Cached resources ───────────────────────────────────────────────
@st.cache_resource
def load_resources():
    model = load_model()
    classifier = get_classifier()
    return model, classifier


@st.cache_data(show_spinner="Analyzing your emotions...")
def analyze_emotion(text: str):
    classifier = get_classifier()
    scores = classifier.classify(text)
    return scores


@st.cache_data(show_spinner="Composing your melody...")
def generate_music(text: str, temperature: float, duration: float):
    """Cached music generation."""
    model = load_model()
    midi, label = generate_from_text(
        text=text,
        model=model,
        temperature=temperature,
        n_steps=int(duration * config.FS),
    )
    return midi, label


# ─── UI ─────────────────────────────────────────────────────────────
def main():
    model, classifier = load_resources()

    # ── Title ────────────────────────────────────────────────────────
    st.title("🎵 Emotion Music Generator")
    st.markdown(
        "Describe your mood, and we'll compose a melody that matches your emotions."
    )

    # ── Sidebar ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("How it works")
        st.markdown(
            """
            1. **Write** a diary entry or describe how you feel.
            2. **Analyze** — our AI detects your emotion.
            3. **Generate** — a unique melody is composed for you.
            4. **Listen & download** your personalized music.

            ---
            **Supported emotions (7)**

            | Emotion | Musical style |
            |---|---|
            | 😊 Joy | Fast, bright, bouncy |
            | 😮 Surprise | Erratic, dynamic leaps |
            | 😐 Neutral | Calm, simple, minimal |
            | 😢 Sadness | Slow, minor, sparse |
            | 😰 Fear | Dissonant, unstable |
            | 😠 Anger | Powerful, driving, loud |
            | 🤢 Disgust | Clashing, chromatic |

            ---
            **Model status:**
        """
        )

        if model is not None:
            st.success("✅ AI model loaded")
        else:
            st.info("ℹ️ Using music theory generator (no trained model found)")

        with st.expander("About"):
            st.markdown(
                "Built with Streamlit, PyTorch, and DistilRoBERTa. "
                "Generates MIDI music conditioned on emotion from text."
            )

    # ── Text Input ───────────────────────────────────────────────────
    text = st.text_area(
        "How are you feeling?",
        height=150,
        placeholder="e.g., Today was a beautiful sunny day. I went for a walk in the park and felt completely at peace...",
        help="Write a few sentences describing your mood or experience.",
    )

    col1, col2 = st.columns([1, 3])
    with col1:
        analyze_btn = st.button("Analyze Emotion", type="primary", disabled=not text.strip())
    with col2:
        emotion_placeholder = st.empty()

    # ── Emotion Analysis ─────────────────────────────────────────────
    if analyze_btn and text.strip():
        scores = analyze_emotion(text.strip())
        emotion_label = emotion_scores_to_label(scores)

        # Store in session state
        st.session_state["emotion_scores"] = scores
        st.session_state["emotion_label"] = emotion_label

        # Display dominant emotion
        display_name = DISPLAY_LABELS.get(emotion_label, emotion_label.capitalize())
        emoji = EMOJI_MAP.get(emotion_label, "🎵")
        color = COLOR_MAP.get(emotion_label, "#333")

        emotion_placeholder.markdown(
            f"<h3 style='color:{color};'>{emoji} {display_name}</h3>",
            unsafe_allow_html=True,
        )

        # Emotion bar chart (sorted)
        scores_df = pd.DataFrame(
            {"Emotion": list(scores.keys()), "Score": list(scores.values())}
        ).sort_values("Score", ascending=False)

        st.subheader("Emotion Profile")
        st.bar_chart(scores_df.set_index("Emotion"))

        # Secondary info
        st.caption(f"Detected emotion: **{display_name}** → generates {display_name.lower()} music")

    # ── Generation Parameters ────────────────────────────────────────
    st.subheader("Generation Settings")

    gen_col1, gen_col2 = st.columns(2)
    with gen_col1:
        temperature = st.slider(
            "Creativity",
            min_value=config.MIN_TEMPERATURE,
            max_value=config.MAX_TEMPERATURE,
            value=config.DEFAULT_TEMPERATURE,
            step=0.1,
            help="Lower = more conservative, Higher = more experimental",
        )
    with gen_col2:
        duration = st.select_slider(
            "Length",
            options=[4.0, 6.0, 8.0, 12.0],
            value=6.0,
            format_func=lambda x: f"{int(x)} seconds",
        )

    # ── Generate Button ──────────────────────────────────────────────
    can_generate = text.strip() and "emotion_scores" in st.session_state
    if st.button("Generate Music", type="primary", disabled=not can_generate):
        with st.spinner("Composing your melody..."):
            midi, label = generate_music(
                text=text.strip(),
                temperature=temperature,
                duration=duration,
            )

        if midi is not None:
            st.session_state["generated_midi"] = midi
            st.session_state["generated_label"] = label

            wav_bytes = midi_to_wav(midi)
            midi_bytes = midi_to_bytes(midi)

            if wav_bytes:
                display_name = DISPLAY_LABELS.get(label, label.capitalize())
                st.success(f"✨ Your {display_name.lower()} melody is ready!")

                st.audio(wav_bytes, format="audio/wav")

                dl_col1, dl_col2 = st.columns(2)
                with dl_col1:
                    st.download_button(
                        "Download MIDI",
                        data=midi_bytes,
                        file_name=f"emotion_{label}.mid",
                        mime="audio/midi",
                    )
                with dl_col2:
                    st.download_button(
                        "Download WAV",
                        data=wav_bytes,
                        file_name=f"emotion_{label}.wav",
                        mime="audio/wav",
                    )
            else:
                st.error("Could not synthesize audio. Please try again.")
        else:
            st.error("Generation failed. Try a different description.")

    # ── Display previously generated music ───────────────────────────
    elif "generated_midi" in st.session_state:
        midi = st.session_state["generated_midi"]
        label = st.session_state.get("generated_label", "neutral")
        wav_bytes = midi_to_wav(midi)
        midi_bytes = midi_to_bytes(midi)

        if wav_bytes:
            st.audio(wav_bytes, format="audio/wav")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Download MIDI",
                    data=midi_bytes,
                    file_name=f"emotion_{label}.mid",
                    mime="audio/midi",
                )
            with dl_col2:
                st.download_button(
                    "Download WAV",
                    data=wav_bytes,
                    file_name=f"emotion_{label}.wav",
                    mime="audio/wav",
                )

    # ── Footer ───────────────────────────────────────────────────────
    st.markdown("---")
    st.caption(
        "Emotion Music Generator v1.0 | "
        "Built with Streamlit + PyTorch + 🤗 Transformers"
    )


if __name__ == "__main__":
    main()
