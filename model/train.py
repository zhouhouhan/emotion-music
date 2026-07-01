"""Training loop for EmotionLSTM."""

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

import config
from model.lstm_model import EmotionLSTM, create_model
from model.dataset import EmotionMIDIDataset, compute_class_weights


def train():
    """Run the full training pipeline."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Datasets
    print("Loading datasets...")
    train_dataset = EmotionMIDIDataset(split="train")
    val_dataset = EmotionMIDIDataset(split="val")
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=2
    )

    # Model
    print("Creating model...")
    model = create_model(device)

    # Loss with class weights (handle note sparsity)
    pos_weight = compute_class_weights().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, verbose=True
    )

    # Training state
    best_val_loss = float("inf")
    patience_counter = 0
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(config.MODEL_DIR, "logs"))

    print(f"Training for up to {config.EPOCHS} epochs...")
    for epoch in range(1, config.EPOCHS + 1):
        # Training
        model.train()
        train_loss = 0.0
        for x, y, emotion in train_loader:
            x, y, emotion = x.to(device), y.to(device), emotion.to(device)

            optimizer.zero_grad()
            output = model(x, emotion)
            loss = criterion(output, y)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, emotion in val_loader:
                x, y, emotion = x.to(device), y.to(device), emotion.to(device)
                output = model(x, emotion)
                loss = criterion(output, y)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        # Logging
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        print(f"Epoch {epoch:3d}/{config.EPOCHS} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # Early stopping & checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), config.MODEL_CHECKPOINT_PATH)
            print(f"  -> New best model saved (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.EARLY_STOP_PATIENCE:
                print(f"Early stopping triggered after {epoch} epochs.")
                break

    # Load best checkpoint
    model.load_state_dict(torch.load(config.MODEL_CHECKPOINT_PATH, map_location=device))
    torch.save(model.state_dict(), config.MODEL_FINAL_PATH)
    print(f"Training complete. Best model saved to {config.MODEL_CHECKPOINT_PATH}")

    writer.close()
    return model


if __name__ == "__main__":
    train()
