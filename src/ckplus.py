"""CK+ archive parser, label reader, and subject-level split builder."""

from __future__ import annotations

import csv
import json
import random
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .constants import CKPLUS_ARCHIVES, IMAGE_SUFFIXES, LABEL_TO_EMOTION

SequenceKey = Tuple[str, str]

_IMAGE_NUMBER = re.compile(r"_(\d+)$")
_EMOTION_NUMBER = re.compile(r"_(\d+)_emotion$")
_FACS_NUMBER = re.compile(r"_(\d+)_facs$")
_LANDMARK_NUMBER = re.compile(r"_(\d+)_landmarks$")


@dataclass(frozen=True)
class CkplusSequence:
    subject: str
    sequence: str
    label_id: Optional[int]
    emotion: Optional[str]
    image_members: Tuple[str, ...]
    landmark_members: Tuple[str, ...] = ()
    peak_frame_number: Optional[int] = None
    facs_member: Optional[str] = None
    facs_entry_count: int = 0
    facs_max_intensity: Optional[float] = None

    @property
    def key(self) -> SequenceKey:
        return (self.subject, self.sequence)

    @property
    def frame_count(self) -> int:
        return len(self.image_members)

    @property
    def has_expression(self) -> bool:
        return self.label_id in LABEL_TO_EMOTION

    def weak_intensity(self, frame_index: int) -> Optional[float]:
        """Return a sequence-position proxy in [0, 1]."""
        if not self.has_expression or self.peak_frame_number is None:
            return None
        frames = _frame_numbers(self.image_members)
        if not frames:
            return None
        if frame_index < 0 or frame_index >= len(frames):
            raise IndexError("frame_index outside sequence")
        first_number = frames[0]
        span = max(1, self.peak_frame_number - first_number)
        value = (frames[frame_index] - first_number) / float(span)
        return float(np.clip(value, 0.0, 1.0))


@dataclass
class CkplusCatalog:
    images: Dict[SequenceKey, Tuple[str, ...]] = field(default_factory=dict)
    landmarks: Dict[SequenceKey, Tuple[str, ...]] = field(default_factory=dict)
    emotion_labels: Dict[SequenceKey, Tuple[int, int]] = field(default_factory=dict)
    facs: Dict[SequenceKey, str] = field(default_factory=dict)
    ignored_image_members: int = 0

    def sequences(self) -> List[CkplusSequence]:
        records: List[CkplusSequence] = []
        for key, image_members in sorted(self.images.items()):
            emotion_record = self.emotion_labels.get(key)
            label_id = emotion_record[1] if emotion_record else None
            peak_number = emotion_record[0] if emotion_record else None
            facs_member = self.facs.get(key)
            facs_values = _read_facs_values(facs_member) if facs_member else []
            intensities = [value for _, value in facs_values if value is not None]
            records.append(
                CkplusSequence(
                    subject=key[0],
                    sequence=key[1],
                    label_id=label_id,
                    emotion=LABEL_TO_EMOTION.get(label_id),
                    image_members=image_members,
                    landmark_members=self.landmarks.get(key, ()),
                    peak_frame_number=peak_number,
                    facs_member=facs_member,
                    facs_entry_count=len(facs_values),
                    facs_max_intensity=max(intensities) if intensities else None,
                )
            )
        return records

    def expressed_sequences(self) -> List[CkplusSequence]:
        return [item for item in self.sequences() if item.has_expression]

    def frame_count(self) -> int:
        return sum(len(members) for members in self.images.values())

    def statistics(self) -> Dict[str, object]:
        sequences = self.sequences()
        expressed = [item for item in sequences if item.has_expression]
        subjects = sorted({subject for subject, _ in self.images})
        class_counts = {name: 0 for name in LABEL_TO_EMOTION.values()}
        for item in expressed:
            class_counts[item.emotion] = class_counts.get(item.emotion, 0) + 1
        labeled_without_facs = [
            f"{item.subject}/{item.sequence}"
            for item in expressed
            if not item.facs_member
        ]
        frames_without_landmarks = sum(
            max(0, len(images) - len(self.landmarks.get(key, ())))
            for key, images in self.images.items()
        )
        return {
            "subjects": len(subjects),
            "sequences": len(sequences),
            "images": self.frame_count(),
            "expression_sequences": len(expressed),
            "neutral_or_unlabelled_sequences": len(sequences) - len(expressed),
            "emotion_label_files": len(self.emotion_labels),
            "facs_files": len(self.facs),
            "frames_without_ckplus_landmarks": frames_without_landmarks,
            "ignored_image_members": self.ignored_image_members,
            "class_counts": class_counts,
            "labeled_sequences_without_facs": labeled_without_facs,
            "subject_ids": subjects,
        }


def _member_key(member: str) -> Optional[Tuple[SequenceKey, str]]:
    parts = PurePosixPath(member).parts
    for index in range(len(parts) - 2):
        subject = parts[index]
        sequence = parts[index + 1]
        if subject.startswith("S") and subject[1:].isdigit() and sequence.isdigit():
            return (subject, sequence), parts[-1]
    return None


def _frame_number(filename: str, kind: str) -> Optional[int]:
    pattern = _IMAGE_NUMBER if kind == "image" else {
        "emotion": _EMOTION_NUMBER,
        "facs": _FACS_NUMBER,
        "landmarks": _LANDMARK_NUMBER,
    }[kind]
    parsed = pattern.search(Path(filename).stem)
    return int(parsed.group(1)) if parsed else None


def load_ckplus_catalog(
    archives: Mapping[str, Path] = CKPLUS_ARCHIVES,
) -> CkplusCatalog:
    for name in ("images", "emotion"):
        path = Path(archives[name])
        if not path.is_file():
            raise FileNotFoundError(f"缺少 CK+ {name} 压缩包：{path}")

    catalog = CkplusCatalog()
    with zipfile.ZipFile(archives["images"]) as archive:
        for member in archive.namelist():
            parsed = _member_key(member)
            if parsed is None or member.endswith("/"):
                continue
            key, filename = parsed
            if Path(filename).suffix.lower() in IMAGE_SUFFIXES:
                catalog.images.setdefault(key, []).append(member)
            else:
                catalog.ignored_image_members += 1

    catalog.images = {
        key: tuple(sorted(members, key=_image_sort_key))
        for key, members in catalog.images.items()
    }

    for archive_name, target in (
        ("landmarks", catalog.landmarks),
        ("facs", catalog.facs),
    ):
        path = Path(archives[archive_name])
        if not path.is_file():
            continue
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if member.endswith("/"):
                    continue
                parsed = _member_key(member)
                if parsed is None:
                    continue
                key, filename = parsed
                if target is catalog.landmarks and filename.endswith("_landmarks.txt"):
                    target.setdefault(key, []).append(member)
                elif target is catalog.facs and filename.endswith("_facs.txt"):
                    target[key] = member

    catalog.landmarks = {
        key: tuple(sorted(members, key=_landmark_sort_key))
        for key, members in catalog.landmarks.items()
    }

    with zipfile.ZipFile(archives["emotion"]) as archive:
        for member in archive.namelist():
            if member.endswith("/") or not member.endswith("_emotion.txt"):
                continue
            parsed = _member_key(member)
            if parsed is None:
                continue
            key, filename = parsed
            frame_number = _frame_number(filename, "emotion")
            label_id = _read_single_int(archive, member)
            if frame_number is not None and label_id is not None:
                catalog.emotion_labels[key] = (frame_number, label_id)
    return catalog


def _image_sort_key(member: str) -> int:
    return _frame_number(PurePosixPath(member).name, "image") or -1


def _landmark_sort_key(member: str) -> int:
    return _frame_number(PurePosixPath(member).name, "landmarks") or -1


def _frame_numbers(members: Sequence[str]) -> List[int]:
    return [
        number
        for number in (
            _frame_number(PurePosixPath(member).name, "image")
            for member in members
        )
        if number is not None
    ]


def _read_single_int(archive: zipfile.ZipFile, member: str) -> Optional[int]:
    text = archive.read(member).decode("utf-8", errors="replace").strip()
    if not text:
        return None
    return int(float(text.splitlines()[0].strip()))


def _read_facs_values(member: str) -> List[Tuple[int, Optional[float]]]:
    with zipfile.ZipFile(CKPLUS_ARCHIVES["facs"]) as archive:
        text = archive.read(member).decode("utf-8", errors="replace")
    values: List[Tuple[int, Optional[float]]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            action_unit = int(float(fields[0]))
            intensity = float(fields[1])
        except ValueError:
            continue
        if np.isfinite(intensity):
            values.append((action_unit, intensity))
    return values


def read_ckplus_image(sequence: CkplusSequence, frame_index: int) -> np.ndarray:
    import cv2

    member = sequence.image_members[frame_index]
    with zipfile.ZipFile(CKPLUS_ARCHIVES["images"]) as archive:
        content = archive.read(member)
    image_bgr = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"OpenCV 无法解码 {member}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def read_ckplus_landmarks(
    sequence: CkplusSequence,
    frame_index: int,
) -> Optional[np.ndarray]:
    if frame_index >= len(sequence.landmark_members):
        return None
    member = sequence.landmark_members[frame_index]
    with zipfile.ZipFile(CKPLUS_ARCHIVES["landmarks"]) as archive:
        text = archive.read(member).decode("utf-8", errors="replace")
    points = np.asarray(
        [
            [float(value) for value in line.split()[:2]]
            for line in text.splitlines()
            if len(line.split()) >= 2
        ],
        dtype=np.float32,
    )
    if points.shape != (68, 2):
        raise ValueError(f"{member} 应为 68 个二维点，实际为 {points.shape}")
    return points


def read_ckplus_facs(sequence: CkplusSequence) -> Dict[int, float]:
    if not sequence.facs_member:
        return {}
    return {
        action_unit: float(intensity)
        for action_unit, intensity in _read_facs_values(sequence.facs_member)
        if intensity is not None
    }


def build_frame_manifest(sequences: Iterable[CkplusSequence]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for item in sequences:
        for index, image_member in enumerate(item.image_members):
            landmark_member = (
                item.landmark_members[index]
                if index < len(item.landmark_members)
                else ""
            )
            rows.append(
                {
                    "subject": item.subject,
                    "sequence": item.sequence,
                    "frame_index": index,
                    "image_member": image_member,
                    "landmark_member": landmark_member,
                    "label_id": item.label_id,
                    "emotion": item.emotion,
                    "has_expression": int(item.has_expression),
                    "peak_frame_number": item.peak_frame_number,
                    "weak_intensity": item.weak_intensity(index),
                    "facs_max_intensity": item.facs_max_intensity,
                }
            )
    return rows


def assign_subject_splits(
    sequences: Iterable[CkplusSequence],
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
) -> Dict[str, object]:
    """Create deterministic subject-level splits with no subject leakage."""
    records = list(sequences)
    subjects = sorted({item.subject for item in records if item.has_expression})
    if len(subjects) < 3:
        raise ValueError("至少需要三个有表情标签的受试者才能划分")

    rng = random.Random(seed)
    shuffled = subjects[:]
    rng.shuffle(shuffled)
    validation_count = max(1, int(round(len(subjects) * validation_ratio)))
    test_count = max(
        1,
        int(round(len(subjects) * (1.0 - train_ratio - validation_ratio))),
    )
    validation_subjects = sorted(shuffled[:validation_count])
    test_subjects = sorted(
        shuffled[validation_count : validation_count + test_count]
    )
    excluded = set(validation_subjects) | set(test_subjects)
    train_subjects = sorted(subject for subject in subjects if subject not in excluded)
    return {
        "train": train_subjects,
        "validation": validation_subjects,
        "test": test_subjects,
        "seed": seed,
    }


def write_dataset_outputs(
    catalog: CkplusCatalog,
    output_dir: Path,
    seed: int = 42,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    sequences = catalog.sequences()
    expressed = [item for item in sequences if item.has_expression]
    stats = catalog.statistics()
    splits = assign_subject_splits(expressed, seed=seed)
    subject_to_split = {
        subject: split
        for split in ("train", "validation", "test")
        for subject in splits[split]  # type: ignore[index]
    }

    rows = build_frame_manifest(sequences)
    with (output_dir / "frame_manifest.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sequence_rows = []
    for item in sequences:
        sequence_rows.append(
            {
                "subject": item.subject,
                "sequence": item.sequence,
                "split": subject_to_split.get(item.subject, "excluded"),
                "label_id": item.label_id,
                "emotion": item.emotion,
                "frame_count": item.frame_count,
                "peak_frame_number": item.peak_frame_number,
                "facs_entry_count": item.facs_entry_count,
                "facs_max_intensity": item.facs_max_intensity,
            }
        )
    with (output_dir / "sequences.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sequence_rows[0]))
        writer.writeheader()
        writer.writerows(sequence_rows)

    split_counts = {}
    for split in ("train", "validation", "test"):
        split_subjects = splits[split]
        assert isinstance(split_subjects, list)
        selected = [item for item in expressed if item.subject in split_subjects]
        split_counts[split] = {
            "subjects": len(split_subjects),
            "sequences": len(selected),
            "images": sum(item.frame_count for item in selected),
            "class_counts": {
                emotion: sum(item.emotion == emotion for item in selected)
                for emotion in LABEL_TO_EMOTION.values()
            },
        }
    payload = {
        "statistics": stats,
        "splits": splits,
        "split_counts": split_counts,
        "weak_label_definition": (
            "(frame_number - first_frame_number) / "
            "(peak_frame_number - first_frame_number), clipped to [0, 1]"
        ),
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "splits.json").write_text(
        json.dumps(splits, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload
