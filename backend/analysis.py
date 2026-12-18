from __future__ import annotations

import math
from pathlib import Path
from typing import Any


STEMS = ("vocals", "drums_percussion", "bass", "guitar", "piano_keys", "other")
STEM_LABELS = {
    "vocals": "Vocals",
    "drums_percussion": "Tabla / Percussion",
    "bass": "Bass",
    "guitar": "Guitar",
    "piano_keys": "Piano / Keys",
    "other": "Other",
}


def _number(value: Any) -> float:
    try:
        return float(value[0])
    except (TypeError, IndexError):
        return float(value)


def analyze_track(audio_path: str | Path) -> dict[str, Any]:
    """Analyze the uploaded audio with librosa and estimate broad song sections."""
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "librosa is required for audio analysis; install requirements.txt"
        ) from exc

    signal, sample_rate = librosa.load(str(audio_path), sr=None, mono=True)
    duration = float(librosa.get_duration(y=signal, sr=sample_rate))
    if duration <= 0:
        raise ValueError("The uploaded audio contains no analyzable samples")

    hop_length = 512
    onset_envelope = librosa.onset.onset_strength(
        y=signal, sr=sample_rate, hop_length=hop_length
    )
    tempo = _number(
        librosa.feature.tempo(
            onset_envelope=onset_envelope,
            sr=sample_rate,
            hop_length=hop_length,
        )
    )
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("Could not estimate a valid BPM from the uploaded audio")
    onset_frames = librosa.onset.onset_detect(
        y=signal, sr=sample_rate, hop_length=hop_length
    )
    onset_times = librosa.frames_to_time(
        onset_frames, sr=sample_rate, hop_length=hop_length
    ).tolist()
    beat_period = 60.0 / tempo
    first_beat = float(onset_times[0]) if onset_times else 0.0
    beat_times = []
    beat_time = first_beat
    while beat_time < duration:
        beat_times.append(beat_time)
        beat_time += beat_period

    sections = _detect_sections(librosa, signal, sample_rate, duration)
    section_method = sections.pop(0)
    return {
        "duration_sec": round(duration, 3),
        "bpm": round(tempo, 2),
        "beats": [round(float(value), 3) for value in beat_times],
        "onsets": [round(float(value), 3) for value in onset_times],
        "section_method": section_method,
        "sections": sections,
    }


def _detect_sections(
    librosa: Any, signal: Any, sample_rate: int, duration: float
) -> list[Any]:
    try:
        mfcc = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=13)
        if mfcc.shape[1] < 4:
            raise ValueError("Not enough frames for section estimation")
        boundaries = librosa.segment.agglomerative(mfcc, k=4)
        candidate_times = sorted(
            {
                round(float(frame) * 512 / sample_rate, 3)
                for frame in boundaries
                if 0 < float(frame) * 512 / sample_rate < duration
            }
        )
        midpoint_candidates = [
            value for value in candidate_times if duration * 0.2 <= value <= duration * 0.8
        ]
        midpoint = (
            min(midpoint_candidates, key=lambda value: abs(value - duration * 0.5))
            if midpoint_candidates
            else duration * 0.5
        )
        intro_end = round(duration * 0.1, 3)
        outro_start = round(duration * 0.9, 3)
        midpoint = round(min(max(midpoint, intro_end), outro_start), 3)
        edges = [0.0, intro_end, midpoint, outro_start, round(duration, 3)]
        names = ("Intro", "Mukhda / Verse", "Antara / Chorus", "Outro")
        sections = [
            {"start_sec": edges[i], "end_sec": edges[i + 1], "name": names[i]}
            for i in range(4)
        ]
        return ["librosa MFCC clustering; section labels are heuristic", *sections]
    except (AttributeError, ValueError, TypeError):
        return [
            "duration-based practice estimate",
            *_estimate_sections(duration),
        ]


def _estimate_sections(duration: float) -> list[dict[str, Any]]:
    intro_end = min(12.0, duration * 0.1)
    outro_start = max(intro_end, duration - min(12.0, duration * 0.1))
    middle_length = outro_start - intro_end
    middle_sections = max(2, round(middle_length / 30))
    sections: list[dict[str, Any]] = [
        {"start_sec": 0.0, "end_sec": round(intro_end, 3), "name": "Intro"}
    ]
    for index in range(middle_sections):
        start = intro_end + middle_length * index / middle_sections
        end = intro_end + middle_length * (index + 1) / middle_sections
        name = "Mukhda / Verse" if index % 2 == 0 else "Antara / Chorus"
        sections.append(
            {"start_sec": round(start, 3), "end_sec": round(end, 3), "name": name}
        )
    sections.append(
        {"start_sec": round(outro_start, 3), "end_sec": round(duration, 3), "name": "Outro"}
    )
    return sections


def build_cues(
    stem: str,
    analysis: dict[str, Any],
    *,
    max_cues: int = 300,
) -> list[dict[str, Any]]:
    """Create concise, time-aligned practice prompts for each instrument."""
    beats = analysis.get("beats", [])
    duration = float(analysis.get("duration_sec", 0))
    if stem == "drums_percussion":
        interval = 4
        prompt = "Tabla bol: Dha Dhin Dhin Dha — keep the groove steady."
    elif stem == "guitar":
        interval = 4
        prompt = "Guitar: steady down-up strums; listen for the chord change."
    elif stem == "bass":
        interval = 2
        prompt = "Bass: lock your note to the kick and root pulse."
    elif stem == "piano_keys":
        interval = 4
        prompt = "Keys: mark the chord on the first beat and hold through the bar."
    elif stem == "vocals":
        interval = 4
        prompt = "Vocals: breathe with the phrase and come in on the next bar."
    else:
        interval = 4
        prompt = "Listen for the supporting part and follow the section change."

    times = [float(value) for value in beats[::interval]]
    for section in analysis.get("sections", []):
        times.append(float(section["start_sec"]))
    if not times:
        times = [0.0]
    unique_times = sorted({round(max(0.0, min(value, duration)), 3) for value in times})
    return [
        {"time_sec": value, "text": _section_prompt(value, analysis, prompt)}
        for value in unique_times[:max_cues]
    ]


def _section_prompt(time_sec: float, analysis: dict[str, Any], prompt: str) -> str:
    section = next(
        (
            item["name"]
            for item in analysis.get("sections", [])
            if item["start_sec"] <= time_sec < item["end_sec"]
        ),
        None,
    )
    return f"{section}: {prompt}" if section else prompt
