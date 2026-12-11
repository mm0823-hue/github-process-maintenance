"""Train the HOG+LBP+geometry SVM from CK+ peak frames."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ckplus import (
    CkplusSequence,
    assign_subject_splits,
    load_ckplus_catalog,
    read_ckplus_image,
    read_ckplus_landmarks,
)
from src.classifier import DEFAULT_MODEL_PATH, ExpressionClassifier
from src.constants import EMOTION_CLASSES
from src.features import extract_feature_vector
from src.preprocess import align_face_by_eyes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "classifier",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c-value", type=float, default=5.0)
    return parser.parse_args()


def peak_index(sequence: CkplusSequence) -> int:
    if sequence.peak_frame_number is None:
        return sequence.frame_count - 1
    for index, member in enumerate(sequence.image_members):
        match = re.search(r"_(\d+)$", Path(member).stem)
        if match and int(match.group(1)) == sequence.peak_frame_number:
            return index
    return sequence.frame_count - 1


def frame_bundle(sequence: CkplusSequence) -> Tuple[np.ndarray, np.ndarray]:
    index = peak_index(sequence)
    image = read_ckplus_image(sequence, index)
    landmarks = read_ckplus_landmarks(sequence, index)
    if landmarks is None:
        raise ValueError(f"{sequence.key} 缺少关键点")
    box = (
        float(np.min(landmarks[:, 0])),
        float(np.min(landmarks[:, 1])),
        float(np.ptp(landmarks[:, 0])),
        float(np.ptp(landmarks[:, 1])),
    )
    aligned = align_face_by_eyes(image, landmarks, box).image
    feature = extract_feature_vector(aligned, landmarks, box).vector
    return feature, landmarks


def prepare_split_frames(
    sequences: Sequence[CkplusSequence],
    selected_subjects: set[str],
) -> Tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    labels: List[str] = []
    selected = [
        item
        for item in sequences
        if item.has_expression and item.subject in selected_subjects
    ]
    for number, sequence in enumerate(selected, start=1):
        feature, _ = frame_bundle(sequence)
        features.append(feature)
        labels.append(str(sequence.emotion))
        print(
            f"feature {number}/{len(selected)} "
            f"{sequence.subject}/{sequence.sequence}"
        )
    return np.asarray(features, dtype=np.float32), np.asarray(labels)


def evaluate(
    estimator: ExpressionClassifier,
    features: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, object]:
    predictions = estimator.estimator.predict(features)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=list(EMOTION_CLASSES),
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            labels,
            predictions,
            labels=list(EMOTION_CLASSES),
        ).tolist(),
        "labels": list(EMOTION_CLASSES),
    }


def main() -> int:
    args = parse_args()
    catalog = load_ckplus_catalog()
    expressed = catalog.expressed_sequences()
    splits = assign_subject_splits(expressed, seed=args.seed)
    for name in ("train", "validation", "test"):
        assert isinstance(splits[name], list)

    train_features, train_labels = prepare_split_frames(
        expressed,
        set(splits["train"]),
    )
    test_features, test_labels = prepare_split_frames(
        expressed,
        set(splits["test"]),
    )
    classifier = ExpressionClassifier(model_path=None)
    classifier.train(
        train_features,
        train_labels.tolist(),
        seed=args.seed,
        c_value=args.c_value,
    )
    metrics = evaluate(classifier, test_features, test_labels)
    classifier.metadata["split"] = "CK+ subject-level test split"
    classifier.metadata["train_sequences"] = int(len(train_labels))
    classifier.metadata["test_sequences"] = int(len(test_labels))
    classifier.save(args.model_path)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "classifier_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.results_dir / "confusion_matrix.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\predicted", *EMOTION_CLASSES])
        for label, row in zip(EMOTION_CLASSES, metrics["confusion_matrix"]):
            writer.writerow([label, *row])
    print(
        json.dumps(
            {
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "model": str(args.model_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
