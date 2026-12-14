from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


COHORT = Path("paper/av_asd_cohort.csv")
ANNOTATIONS = Path("data/raw/AV-ASD_repo/dataset/csvs/dataset.csv")
MODEL_IDS = {"asr": "openai/whisper-base.en", "text": "distilbert-base-uncased"}
WINDOW_SECONDS = 10
AUDIO_RATE = 16_000
VIDEO_FRAMES = 50
VIDEO_RATE = 5
AUDIO_FRAMES = 313
FEATURE_PROTOCOL = "avasd-behavior-v2"
UNAVAILABLE_SPEECH = {"no_intelligible_child_speech", "non_english", "uncertain_speaker", "overlapping_speech"}
DIAGNOSTIC_TERMS = re.compile(
    r"\b(?:autism spectrum disorder|autism|autistic|ASD|ADOS(?:-2)?|DSM(?:-5)?|"
    r"M-CHAT(?:-R/F)?|Asperger(?:'s)?)\b", re.IGNORECASE
)


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_cohort(path: Path, annotations: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        cohort = list(csv.DictReader(source))
    with annotations.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    by_id = {row["Video_ID"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate clip IDs in AV-ASD annotations.")
    ids = set()
    for clip in cohort:
        clip_id = clip["clip_id"]
        if clip_id in ids or clip_id not in by_id:
            raise ValueError(f"Duplicate or unannotated clip {clip_id}.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+_\d+_\d+", clip_id):
            raise ValueError(f"Invalid AV-ASD clip ID {clip_id!r}.")
        if clip["source_group"] != clip_id.rsplit("_", 2)[0]:
            raise ValueError(f"Invalid source group for {clip_id}.")
        row = by_id[clip_id]
        has_behavior = any(v == "1" for k, v in row.items() if k not in ("Video_ID", "Background"))
        expected = int(row["Background"] != "1" and has_behavior)
        clip["label"] = int(clip["label"])
        if clip["label"] != expected:
            raise ValueError(f"Manifest label disagrees with AV-ASD annotations for {clip_id}.")
        ids.add(clip_id)
    if not cohort or len({clip["label"] for clip in cohort}) != 2:
        raise ValueError("The cohort must include both annotated classes.")
    return sorted(cohort, key=lambda clip: clip["clip_id"])


def read_reviewed_intervals(path: Path, clip_ids: set[str], *, statuses=None) -> dict:
    """A blank start/end pair explicitly records a reviewed clip without child speech."""
    intervals: dict[str, list] = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            clip_id = row["clip_id"]
            start, end = row["start_seconds"].strip(), row["end_seconds"].strip()
            if clip_id not in clip_ids:
                raise ValueError(f"Unknown clip in speech review: {clip_id}.")
            status = row.get("status", "english_child_speech" if start and end else "no_intelligible_child_speech")
            status = status.strip()
            if (status not in UNAVAILABLE_SPEECH | {"english_child_speech"}
                    or (status == "english_child_speech") != bool(start and end) or bool(start) != bool(end)):
                raise ValueError(f"Missing or inconsistent speech-review status for {clip_id}.")
            if statuses is not None:
                if statuses.setdefault(clip_id, status) != status:
                    raise ValueError(f"Conflicting speech-review statuses for {clip_id}.")
            spans = intervals.setdefault(clip_id, [])
            if not start and not end:
                spans.append(None)
                continue
            start, end = float(start), float(end)
            if not 0 <= start < end <= WINDOW_SECONDS:
                raise ValueError(f"Invalid child speech interval for {clip_id}.")
            spans.append((start, end))
    if missing := clip_ids - intervals.keys():
        raise ValueError(f"Speech review is missing for {len(missing)} clips.")
    for clip_id, spans in intervals.items():
        if spans == [None]:
            intervals[clip_id] = []
        elif None in spans:
            raise ValueError(f"Conflicting child speech annotations for {clip_id}.")
        else:
            spans.sort()
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError(f"Overlapping child speech intervals for {clip_id}.")
    return intervals


def read_landmarks(path: Path) -> list[int]:
    regions = json.loads(path.read_text(encoding="utf-8-sig"))
    indices = []
    names = ("eyes", "lips", "brows")
    if tuple(len(regions[name]) for name in names) not in ((32, 36, 24), (32, 40, 20)):
        raise ValueError("Use 32 eye indices and either 36 lip / 24 brow or 40 lip / 20 brow indices.")
    for region in names:
        subset = regions[region]
        if any(type(i) is not int or not 0 <= i < 468 for i in subset):
            raise ValueError(f"Invalid mesh indices in the {region} region.")
        indices.extend(subset)
    if len(set(indices)) != 92:
        raise ValueError("The landmark regions must contain 92 distinct indices.")
    return indices


def extract_video(path: Path, extractor, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps < VIDEO_RATE:
            raise ValueError(f"Cannot sample {VIDEO_RATE} Hz landmarks from {path}.")
        video = np.zeros((VIDEO_FRAMES, 92, 3), dtype=np.float32)
        mask = np.zeros(VIDEO_FRAMES, dtype=bool)
        target = 0
        frame_index = 0
        while target < VIDEO_FRAMES:
            readable, frame = capture.read()
            if not readable:
                break
            if frame_index >= round(target * fps / VIDEO_RATE):
                points = extractor.extract_frame_landmarks(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if points is not None:
                    if len(points) < 474:
                        raise ValueError("The face model must provide both MediaPipe iris centers.")
                    pupil_distance = np.linalg.norm(points[468] - points[473])
                    if np.isfinite(points).all() and pupil_distance > 1e-8:
                        video[target] = (points[indices] - points[168]) / pupil_distance
                        mask[target] = True
                target += 1
            frame_index += 1
        if target == 0:
            raise ValueError(f"No decodable frames in {path}.")
        return video, mask
    finally:
        capture.release()


def extract_audio(waveform: np.ndarray) -> np.ndarray:
    import librosa

    waveform = librosa.util.fix_length(waveform, size=WINDOW_SECONDS * AUDIO_RATE)
    mfcc = librosa.feature.mfcc(
        y=waveform, sr=AUDIO_RATE, n_mfcc=40, n_mels=40, fmin=50, fmax=8000,
        n_fft=512, hop_length=160, win_length=400, window="hann", htk=True,
        center=True, pad_mode="constant",
    )
    # A 10 ms hop yields about 1000 frames. Pool to the reported network input width.
    return torch.nn.functional.adaptive_avg_pool1d(torch.from_numpy(mfcc), AUDIO_FRAMES).numpy()


def extract_text(waveform: np.ndarray, spans: list[tuple[float, float]], asr) -> str:
    segments = []
    for start, end in spans:
        signal = waveform[round(start * AUDIO_RATE):round(end * AUDIO_RATE)]
        if len(signal) == 0 or end > len(waveform) / AUDIO_RATE + 1 / AUDIO_RATE:
            raise ValueError("A reviewed child speech interval extends past the actual audio.")
        transcribed = asr({"raw": signal, "sampling_rate": AUDIO_RATE})
        segments.append(DIAGNOSTIC_TERMS.sub(" ", transcribed["text"]))
    return " ".join(" ".join(segments).lower().split())


def prepare(args) -> None:
    import librosa
    from transformers import pipeline

    from src.data_processing.extract_text_embeddings import extract_embeddings
    from src.data_processing.extract_video_landmarks import MediaPipeFaceMeshExtractor

    for revision in (args.whisper_revision, args.distilbert_revision):
        if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise ValueError("Model revisions must be full Hugging Face Git commit hashes.")
    cohort = read_cohort(args.cohort, args.annotations)
    speech_statuses = {}
    intervals = read_reviewed_intervals(args.speech_intervals, {clip["clip_id"] for clip in cohort},
                                        statuses=speech_statuses)
    indices = read_landmarks(args.landmark_indices)
    paths = [(args.raw_video / f"{clip['clip_id']}.mp4", args.raw_audio / f"{clip['clip_id']}.wav") for clip in cohort]
    missing = [path for pair in paths for path in pair if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} media files are missing, including {missing[0]}.")
    args.output.mkdir(parents=True, exist_ok=False)
    extractor = MediaPipeFaceMeshExtractor(model_path=args.face_model)
    if not extractor.use_tasks_api:
        raise RuntimeError("The revised protocol requires the MediaPipe Tasks Face Landmarker with iris landmarks.")
    asr_device = 0 if torch.cuda.is_available() else -1
    asr = pipeline("automatic-speech-recognition", model=MODEL_IDS["asr"],
                   revision=args.whisper_revision, device=asr_device)
    feature_records = []
    texts = []
    media_hashes = {}
    for clip, (vp, ap) in zip(cohort, paths):
        video, mask = extract_video(vp, extractor, indices)
        waveform, _ = librosa.load(ap, sr=AUDIO_RATE, mono=True, duration=WINDOW_SECONDS)
        if not len(waveform):
            raise ValueError(f"No decodable audio in {ap}.")
        clip_id = clip["clip_id"]
        media_hashes[clip_id] = {"video": sha256(vp), "audio": sha256(ap)}
        feature_records.append((clip_id, video, mask, extract_audio(waveform)))
        texts.append(extract_text(waveform, intervals[clip_id], asr))
    present = [i for i, transcript in enumerate(texts) if transcript]
    if not present:
        raise ValueError("A trimodal benchmark requires at least one usable reviewed child-speech transcript.")
    text_features = torch.zeros((len(texts), 768), dtype=torch.float32)
    text_features[present] = extract_embeddings([texts[i] for i in present], model_name=MODEL_IDS["text"], pooling="cls",
                                               max_length=256, model_revision=args.distilbert_revision)
    hashes = {}
    for (clip_id, video, mask, audio), text in zip(feature_records, text_features):
        path = args.output / f"{clip_id}.npz"
        np.savez_compressed(path, video=video, video_mask=mask, audio=audio, text=text.numpy())
        hashes[clip_id] = sha256(path)
    provenance = {
        "protocol": FEATURE_PROTOCOL,
        "extractor_sha256": sha256(Path(__file__)),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "librosa", "mediapipe", "opencv-contrib-python", "transformers")
        },
        "cohort_sha256": sha256(args.cohort), "annotations_sha256": sha256(args.annotations),
        "speech_review_sha256": sha256(args.speech_intervals), "landmarks_sha256": sha256(args.landmark_indices),
        "landmark_regions": json.loads(args.landmark_indices.read_text(encoding="utf-8-sig")),
        "speech_review_counts": {
            str(label): {status: sum(clip["label"] == label and speech_statuses[clip["clip_id"]] == status
                                     for clip in cohort) for status in sorted(set(speech_statuses.values()))}
            for label in (0, 1)
        },
        "text_missing": "zero raw vector and zero latent embedding; applies to unavailable speech or empty filtered ASR",
        "face_model_sha256": sha256(args.face_model),
        "whisper": [MODEL_IDS["asr"], args.whisper_revision],
        "distilbert": [MODEL_IDS["text"], args.distilbert_revision],
        "feature_sha256": hashes, "media_sha256": media_hashes,
        "mfcc_time_pooling": "adaptive_average_313_frames",
    }
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")


class PaperFeatureDataset(Dataset):
    """Load exactly the manifest's verified feature set into memory."""

    def __init__(self, feature_dir: Path, cohort_path: Path, annotations: Path):
        self.cohort = read_cohort(cohort_path, annotations)
        self.provenance = json.loads((feature_dir / "provenance.json").read_text(encoding="utf-8"))
        self.active_ids = [clip["clip_id"] for clip in self.cohort]
        self.labels_map = {clip["clip_id"]: clip["label"] for clip in self.cohort}
        self.groups = [clip["source_group"] for clip in self.cohort]
        hashes = self.provenance["feature_sha256"]
        if (
            self.provenance["protocol"] not in ("ieee-access-reconstruction-v1", FEATURE_PROTOCOL)
            or self.provenance["cohort_sha256"] != sha256(cohort_path)
            or self.provenance["annotations_sha256"] != sha256(annotations)
            or set(hashes) != set(self.active_ids)
        ):
            raise ValueError("Features do not match the requested cohort, annotations, or protocol.")
        self.samples = []
        shapes = {"video": (50, 92, 3), "video_mask": (50,), "audio": (40, 313), "text": (768,)}
        for clip_id in self.active_ids:
            path = feature_dir / f"{clip_id}.npz"
            if sha256(path) != hashes[clip_id]:
                raise ValueError(f"Feature checksum mismatch for {clip_id}.")
            sample = {"sample_id": clip_id, "label": torch.tensor(self.labels_map[clip_id])}
            with np.load(path, allow_pickle=False) as features:
                for key, shape in shapes.items():
                    array = features[key]
                    expected_dtype = np.bool_ if key == "video_mask" else np.float32
                    if array.shape != shape or array.dtype != expected_dtype or not np.isfinite(array).all():
                        raise ValueError(f"Invalid {key} features for {clip_id}.")
                    sample[key] = torch.from_numpy(array)
            self.samples.append(sample)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare features for the IEEE Access protocol.")
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--raw-video", type=Path, default=Path("data/raw/video"))
    parser.add_argument("--raw-audio", type=Path, default=Path("data/raw/audio"))
    parser.add_argument("--face-model", type=Path, default=Path("models/face_landmarker.task"))
    parser.add_argument("--speech-intervals", type=Path, required=True)
    parser.add_argument("--landmark-indices", type=Path, required=True)
    parser.add_argument("--whisper-revision", required=True)
    parser.add_argument("--distilbert-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
