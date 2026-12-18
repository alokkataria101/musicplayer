from __future__ import annotations

import math
import wave
from array import array
from pathlib import Path


def generate_synthetic_song(
    destination: str | Path,
    *,
    duration_sec: float = 8.0,
    sample_rate: int = 22050,
    bpm: float = 96.0,
) -> Path:
    """Write a small layered, stereo PCM song fixture without audio dependencies."""
    if duration_sec <= 0 or sample_rate <= 0 or bpm <= 0:
        raise ValueError("duration_sec, sample_rate, and bpm must be positive")

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = int(duration_sec * sample_rate)
    beat_sec = 60.0 / bpm
    pcm = array("h")
    if pcm.itemsize != 2:
        raise RuntimeError("This platform does not provide 16-bit array samples")

    for frame in range(frames):
        time_sec = frame / sample_rate
        beat_position = time_sec / beat_sec
        beat_phase = beat_position % 1.0
        bar_beat = int(beat_position) % 4

        # A gentle melodic line, a low pulse, chord-like harmonics, and percussion.
        melody_hz = (261.63, 293.66, 329.63, 392.00)[int(beat_position // 2) % 4]
        melody = 0.16 * math.sin(2 * math.pi * melody_hz * time_sec)
        bass_hz = (65.41, 73.42, 82.41, 98.00)[int(beat_position // 4) % 4]
        bass = 0.19 * math.sin(2 * math.pi * bass_hz * time_sec)
        chord_hz = (130.81, 164.81, 196.00)
        guitar = 0.075 * sum(
            math.sin(2 * math.pi * frequency * time_sec) for frequency in chord_hz
        ) / len(chord_hz)
        pluck_envelope = math.exp(-((beat_phase * beat_sec) * 8))
        piano = 0.09 * pluck_envelope * math.sin(
            2 * math.pi * 523.25 * time_sec
        )
        kick = (
            0.25
            * math.exp(-beat_phase * beat_sec * 18)
            * math.sin(2 * math.pi * (55 + 90 * math.exp(-beat_phase * 30)) * time_sec)
            if beat_phase < 0.25 and bar_beat in (0, 2)
            else 0.0
        )
        snare_phase = (beat_position - 1.0) % 2.0
        snare = (
            0.08 * math.sin(2 * math.pi * 1700 * time_sec)
            if snare_phase < 0.035
            else 0.0
        )
        mix = max(-0.95, min(0.95, melody + bass + guitar + piano + kick + snare))
        sample = int(mix * 32767)
        pcm.extend((sample, sample))

    with wave.open(str(output), "wb") as wav_file:
        wav_file.setnchannels(2)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())
    return output


def write_silence_like(reference: str | Path, destination: str | Path) -> Path:
    """Create a silent WAV matching a Demucs WAV stem's length and format."""
    output = Path(destination)
    with wave.open(str(reference), "rb") as source:
        params = source.getparams()
        frame_count = source.getnframes()
        silence = b"\0" * (params.nchannels * params.sampwidth * frame_count)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as target:
        target.setparams(params)
        target.writeframes(silence)
    return output
