"""Suggest speech windows for local review without assigning a speaker or class."""

import argparse
import csv
import json
import math
import os
from importlib.metadata import version
from pathlib import Path
import re
import wave

import numpy as np
from scipy.signal import resample_poly


SAMPLE_RATE = 16000
WINDOW_SECONDS = 10
DETECTOR_OPTIONS = {
    "sampling_rate": SAMPLE_RATE,
    "threshold": 0.35,
    "min_speech_duration_ms": 100,
    "min_silence_duration_ms": 160,
    "speech_pad_ms": 120,
}


def worksheet_ids(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        ids = list(dict.fromkeys(row["clip_id"] for row in csv.DictReader(source)))
    if not ids or any(not re.fullmatch(r"[A-Za-z0-9_-]+_\d+_\d+", clip_id) for clip_id in ids):
        raise ValueError(f"Expected safe AV-ASD clip identifiers in {path}.")
    return ids


def first_window(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit PCM in {path}.")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(rate * WINDOW_SECONDS), dtype="<i2")
    mono = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32) / 32768.0
    if not len(mono):
        raise ValueError(f"Empty audio in {path}.")
    divisor = math.gcd(rate, SAMPLE_RATE)
    return resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor), len(mono) / rate


def prepare(worksheet, double_review, raw_audio, raw_video, output):
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    ids = worksheet_ids(worksheet)
    overlap = set(worksheet_ids(double_review)) if double_review else set()
    if not overlap.issubset(ids):
        raise ValueError("The independent-review worksheet must be a subset of the primary worksheet.")
    torch.set_num_threads(1)
    model = load_silero_vad()
    clips = []
    for clip_id in ids:
        audio = raw_audio / f"{clip_id}.wav"
        video = raw_video / f"{clip_id}.mp4"
        if not video.is_file():
            raise FileNotFoundError(video)
        samples, duration = first_window(audio)
        suggestions = get_speech_timestamps(torch.from_numpy(samples), model, **DETECTOR_OPTIONS)
        clips.append({
            "id": clip_id,
            "video": Path(os.path.relpath(video, output)).as_posix(),
            "duration": duration,
            "independent": clip_id in overlap,
            "suggestions": [[round(item["start"] / SAMPLE_RATE, 3), min(round(item["end"] / SAMPLE_RATE, 3), duration)]
                            for item in suggestions],
        })

    data = {"model": "Silero VAD", "model_version": version("silero-vad"), "options": DETECTOR_OPTIONS,
            "review_window_seconds": WINDOW_SECONDS, "clips": clips}
    page = Path(__file__).with_name("speech_review_player.html").read_text(encoding="utf-8")
    embedded = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")
    output.mkdir(parents=True, exist_ok=False)
    (output / "review.html").write_text(page.replace("__REVIEW_DATA__", embedded), encoding="utf-8")
    with (output / "unverified_speech_candidates.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip_id", "candidate_start_seconds", "candidate_end_seconds", "candidate_status"])
        for clip in clips:
            if clip["suggestions"]:
                writer.writerows((clip["id"], start, end, "unreviewed_speech_candidate")
                                 for start, end in clip["suggestions"])
            else:
                writer.writerow((clip["id"], "", "", "no_candidates_review_still_required"))
    print(f"Prepared {sum(len(clip['suggestions']) for clip in clips)} unverified windows across {len(clips)} clips.")
    print(f"{sum(not clip['suggestions'] for clip in clips)} clips had no detected windows and still need review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worksheet", type=Path, default=Path("runs/speech_review/child_speech_intervals.csv"))
    parser.add_argument("--double-review", type=Path, default=Path("runs/speech_review/double_review.csv"))
    parser.add_argument("--raw-audio", type=Path, default=Path("data/raw/audio"))
    parser.add_argument("--raw-video", type=Path, default=Path("data/raw/video"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.worksheet, args.double_review, args.raw_audio, args.raw_video, args.output)


if __name__ == "__main__":
    main()
