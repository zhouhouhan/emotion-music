"""PyTorch LSTM model for emotion-conditioned music generation."""

import torch
import torch.nn as nn
import config


class EmotionLSTM(nn.Module):
    """LSTM that generates pianoroll frames conditioned on an emotion vector."""

    def __init__(
        self,
        n_pitches: int = None,
        n_emotion: int = None,
        hidden_size: int = None,
        n_layers: int = None,
        dropout: float = None,
        emotion_proj_dim: int = None,
    ):
        super().__init__()
        n_pitches = n_pitches or config.N_PITCHES
        n_emotion = n_emotion or config.EMOTION_DIM
        hidden_size = hidden_size or config.LSTM_HIDDEN
        n_layers = n_layers or config.N_LSTM_LAYERS
        dropout = dropout if dropout is not None else config.DROPOUT
        emotion_proj_dim = emotion_proj_dim or config.EMOTION_PROJ_DIM

        self.n_pitches = n_pitches
        self.n_emotion = n_emotion
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.emotion_proj_dim = emotion_proj_dim

        # Project emotion vector to a higher-dimensional embedding
        self.emotion_proj = nn.Linear(n_emotion, emotion_proj_dim)

        # LSTM
        self.lstm = nn.LSTM(
            input_size=n_pitches + emotion_proj_dim,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )

        # Output projection
        self.output_layer = nn.Linear(hidden_size, n_pitches)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, emotion):
        """Forward pass.

        Args:
            x: (batch, seq_len, n_pitches) pianoroll frames.
            emotion: (batch, n_emotion) emotion vector.

        Returns:
            (batch, seq_len, n_pitches) predicted next-frame probabilities.
        """
        # Project and expand emotion to every time step
        emotion_emb = self.emotion_proj(emotion)  # (batch, emotion_proj_dim)
        emotion_emb = emotion_emb.unsqueeze(1)  # (batch, 1, emotion_proj_dim)
        emotion_emb = emotion_emb.expand(-1, x.size(1), -1)  # (batch, seq_len, proj_dim)

        # Concatenate pitch features with emotion
        combined = torch.cat([x, emotion_emb], dim=-1)  # (batch, seq_len, n_pitches + proj_dim)

        lstm_out, _ = self.lstm(combined)  # (batch, seq_len, hidden_size)
        out = self.output_layer(lstm_out)  # (batch, seq_len, n_pitches)
        return self.sigmoid(out)

    @torch.no_grad()
    def generate(
        self,
        emotion: torch.Tensor,
        seed: torch.Tensor = None,
        n_steps: int = None,
        temperature: float = 1.0,
        seq_len: int = None,
    ):
        """Generate a sequence conditioned on emotion.

        Args:
            emotion: (1, n_emotion) emotion vector.
            seed: (1, T, n_pitches) initial frames. If None, starts from silence.
            n_steps: Number of frames to generate.
            temperature: Sampling temperature.
            seq_len: Model's context window (segment length).

        Returns:
            (1, n_steps, n_pitches) generated pianoroll.
        """
        self.eval()
        n_steps = n_steps or config.MAX_GEN_STEPS
        seq_len = seq_len or config.SEGMENT_LENGTH
        device = next(self.parameters()).device

        if seed is not None:
            context = seed.to(device)
        else:
            context = torch.zeros(1, seq_len, self.n_pitches, device=device)

        generated = []
        emotion = emotion.to(device)

        for _ in range(n_steps):
            # Use last seq_len frames as context
            if context.size(1) > seq_len:
                context = context[:, -seq_len:, :]

            # Get next-frame prediction
            output = self.forward(context, emotion)  # (1, seq_len, n_pitches)
            next_frame_probs = output[:, -1, :]  # (1, n_pitches)

            # Sample with temperature
            if temperature > 0:
                # Apply temperature scaling
                scaled_logits = torch.log(next_frame_probs + 1e-8) / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                # Bernoulli sample per pitch
                next_frame = torch.bernoulli(probs)
            else:
                # Deterministic: threshold at 0.5
                next_frame = (next_frame_probs > 0.5).float()

            generated.append(next_frame)

            # Append to context
            context = torch.cat([context, next_frame.unsqueeze(1)], dim=1)

        return torch.cat(generated, dim=1)


def create_model(device: torch.device = None) -> EmotionLSTM:
    """Create a fresh model instance."""
    model = EmotionLSTM()
    if device:
        model = model.to(device)
    return model
