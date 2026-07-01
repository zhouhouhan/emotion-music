"""Download a subset of the MAESTRO MIDI dataset."""

import os
import zipfile
import random
import requests
from tqdm import tqdm
from pathlib import Path

import config


def download_maestro(url: str = None, dest_dir: str = None, subset_size: int = None):
    """Download and extract a subset of MAESTRO MIDI files."""
    url = url or config.MAESTRO_URL
    dest_dir = dest_dir or config.DATA_DIR
    subset_size = subset_size or config.MAESTRO_SUBSET_SIZE

    zip_path = os.path.join(dest_dir, "maestro-v2.0.0-midi.zip")
    extract_dir = os.path.join(dest_dir, "maestro-v2.0.0")

    # Download if not exists
    if not os.path.exists(zip_path):
        print(f"Downloading MAESTRO from {url}...")
        response = requests.get(url, stream=True, timeout=300)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with open(zip_path, "wb") as f, tqdm(
            desc="Downloading", total=total, unit="B", unit_scale=True
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        print("Download complete.")
    else:
        print("ZIP already exists, skipping download.")

    # Extract
    if not os.path.exists(extract_dir):
        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        print("Extraction complete.")
    else:
        print("Already extracted, skipping.")

    # Gather MIDI files
    all_midi_files = sorted(Path(extract_dir).rglob("*.midi")) + sorted(
        Path(extract_dir).rglob("*.mid")
    )
    all_midi_files = [str(p) for p in all_midi_files]
    print(f"Found {len(all_midi_files)} MIDI files.")

    # Select subset
    if subset_size and subset_size < len(all_midi_files):
        selected = random.sample(all_midi_files, subset_size)
    else:
        selected = all_midi_files

    print(f"Selected {len(selected)} files for processing.")
    return selected


if __name__ == "__main__":
    files = download_maestro()
    for f in files:
        print(f)
