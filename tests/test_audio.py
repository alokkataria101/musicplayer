from __future__ import annotations

import wave
from pathlib import Path

from backend.analysis import _estimate_sections, analyze_track, build_cues
from backend.audio import generate_synthetic_song


ROOT = Path(__file__).resolve().parents[1]


def test_synthetic_fixture_is_valid_and_produces_practice_cues(tmp_path: Path) -> None:
    fixture = ROOT / "samples" / "synthetic_hindi_song.wav"
    if not fixture.is_file():
        fixture = generate_synthetic_song(tmp_path / "synthetic_hindi_song.wav")

    with wave.open(str(fixture), "rb") as audio:
        assert audio.getnchannels() == 2
        assert audio.getsampwidth() == 2
        assert audio.getframerate() == 22050
        assert audio.getnframes() > audio.getframerate()

    cues = build_cues(
        "drums_percussion",
        {
            "duration_sec": 8.0,
            "beats": [0.0, 0.625, 1.25, 1.875, 2.5, 3.125, 3.75, 4.375],
            "sections": [
                {"start_sec": 0.0, "end_sec": 8.0, "name": "Mukhda / Verse"}
            ],
        },
    )
    assert cues[0]["time_sec"] == 0.0
    assert "Tabla bol" in cues[0]["text"]
    assert all(cue["time_sec"] < 8.0 for cue in cues)
    assert {section["name"] for section in _estimate_sections(8.0)} == {
        "Intro",
        "Mukhda / Verse",
        "Antara / Chorus",
        "Outro",
    }


def test_librosa_analyzes_synthetic_fixture() -> None:
    analysis = analyze_track(ROOT / "samples" / "synthetic_hindi_song.wav")

    assert 7.9 <= analysis["duration_sec"] <= 8.1
    assert analysis["bpm"] > 0
    assert analysis["beats"]
    assert analysis["onsets"]
    assert {section["name"] for section in analysis["sections"]} == {
        "Intro",
        "Mukhda / Verse",
        "Antara / Chorus",
        "Outro",
    }
    assert all(
        section["end_sec"] > section["start_sec"] for section in analysis["sections"]
    )
