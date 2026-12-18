from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.analysis import STEMS, STEM_LABELS, analyze_track, build_cues
from backend.audio import write_silence_like


def read_manifest(session_dir: Path) -> dict[str, Any]:
    return json.loads((session_dir / "manifest.json").read_text(encoding="utf-8"))


def write_manifest(session_dir: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
    target = session_dir / "manifest.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(target)


def process_session(session_dir: Path) -> None:
    """Separate, analyze, and save stems; persist failures for the API/UI."""
    manifest = read_manifest(session_dir)
    manifest["status"] = "processing"
    manifest.pop("error", None)
    write_manifest(session_dir, manifest)
    source = session_dir / manifest["source_file"]
    try:
        analysis = analyze_track(source)
        separated_dir, model, device = _separate(source, session_dir / "separated")
        input_name = Path(source.name).stem
        model_output = separated_dir / model / input_name
        if not model_output.is_dir():
            raise RuntimeError(f"Demucs completed but its output was not found: {model_output}")

        stem_dir = session_dir / "stems"
        stem_dir.mkdir(exist_ok=True)
        source_names = {
            "vocals": "vocals",
            "drums_percussion": "drums",
            "bass": "bass",
            "guitar": "guitar",
            "piano_keys": "piano",
            "other": "other",
        }
        missing_stems: list[str] = []
        reference = next(
            (
                model_output / f"{name}.wav"
                for name in ("other", "vocals", "drums", "bass")
                if (model_output / f"{name}.wav").is_file()
            ),
            None,
        )
        if reference is None:
            raise RuntimeError(f"Demucs output has no usable WAV stems: {model_output}")

        for stem, demucs_name in source_names.items():
            candidates = sorted(model_output.glob(f"{demucs_name}.*"))
            destination = stem_dir / f"{stem}.wav"
            if candidates:
                shutil.copy2(candidates[0], destination)
            else:
                write_silence_like(reference, destination)
                missing_stems.append(stem)

        cues = {stem: build_cues(stem, analysis) for stem in STEMS}
        manifest.update(
            {
                "status": "ready",
                "model": model,
                "device": device,
                "analysis": analysis,
                "stems": {
                    stem: {
                        "label": STEM_LABELS[stem],
                        "audio_url": f"/media/{manifest['session_id']}/{stem}",
                        "guide_url": f"/play/{manifest['session_id']}/{stem}?mode=guide",
                        "cues": cues[stem],
                    }
                    for stem in STEMS
                },
                "warnings": [
                    f"No {stem} stem was produced by {model}; a silent track was created."
                    for stem in missing_stems
                ],
            }
        )
        write_manifest(session_dir, manifest)
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        write_manifest(session_dir, manifest)


def _separate(source: Path, output_dir: Path) -> tuple[Path, str, str]:
    """Try the six-stem model, then retry with the four-stem CPU model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts = (("htdemucs_6s", "auto"), ("htdemucs", "cpu"))
    failures: list[str] = []
    for model, device in attempts:
        command = [
            sys.executable,
            "-m",
            "demucs",
            "--name",
            model,
            "--out",
            str(output_dir),
            "--device",
            device,
            str(source),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return output_dir, model, device
        detail = result.stderr.strip() or result.stdout.strip() or "unknown Demucs error"
        failures.append(f"{model} ({device}): {detail[-2000:]}")
    raise RuntimeError(
        "Demucs separation failed with both configured models. " + " | ".join(failures)
    )
