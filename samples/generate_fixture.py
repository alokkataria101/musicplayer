#!/usr/bin/env python3
"""Generate the short synthetic WAV used to try and test Raag Sync Studio."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.audio import generate_synthetic_song


if __name__ == "__main__":
    fixture = generate_synthetic_song(
        Path(__file__).with_name("synthetic_hindi_song.wav")
    )
    print(f"Generated {fixture}")
