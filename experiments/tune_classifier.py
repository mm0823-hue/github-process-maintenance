"""Validation-only SVM tuning, then one final subject-independent test."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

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
from src.constants import EMOTION_CLASSES
from src.features import extract_feature_vector
from src.preprocess import align_face_by_eyes
from train.train_classifier import evaluate, peak_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "classifier_tuning_features.npz",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "classifier_tuning",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "expression_svm.pkl",
    )
    return parser.parse_args()


def build_data(
    sequences: Sequence[CkplusSequence],
) -> Dict[str, np.ndarray]:
    feature_lists: Dict[str, List[np.ndarray]] = {}
    label_lists: Dict[str, List[str]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    for split in ("train", "validation", "test"):
        for feature_name in ("hog", "lbp", "geometry"):
            feature_lists[f"{feature_name}_{split}"] = []
    splits = assign_subject_splits(sequences, seed=42)
    subject_to_split = {
        subject: split
        for split in ("train", "validation", "test")
        for subject in splits[split]
        if isinstance(splits[split], list)
    }
    ordered = [
        item
        for item in sequences
        if item.has_expression and item.subject in subject_to_split
    ]
    for number, sequence in enumerate(ordered, start=1):
        index = peak_index(sequence)
        image = read_ckplus_image(sequence, index)
        landmarks = read_ckplus_landmarks(sequence, index)
        if landmarks is None:
            continue
        box = (
            float(np.min(landmarks[:, 0])),
            float(np.min(landmarks[:, 1])),
            float(np.ptp(landmarks[:, 0])),
            float(np.ptp(landmarks[:, 1])),
        )
        aligned = align_face_by_eyes(image, landmarks, box).image
        bundle = extract_feature_vector(aligned, landmarks, box)
        split = subject_to_split[sequence.subject]
        start = 0
        feature_lists[f"hog_{split}"].append(
            bundle.vector[start : start + bundle.hog_length]
        )
        start += bundle.hog_length
        feature_lists[f"lbp_{split}"].append(
            bundle.vector[start : start + bundle.lbp_length]
        )
        start += bundle.lbp_length
        feature_lists[f"geometry_{split}"].append(
            bundle.vector[start : start + bundle.geometry_length]
        )
        label_lists[split].append(str(sequence.emotion))
        print(
            f"cache {number}/{len(ordered)} "
            f"{sequence.subject}/{sequence.sequence}"
        )
    packed: Dict[str, np.ndarray] = {
        name: np.asarray(values, dtype=np.float32)
        for name, values in feature_lists.items()
    }
    packed.update({
        f"labels_{name}": np.asarray(values)
        for name, values in label_lists.items()
    })
    return packed


def feature_matrix(
    arrays: Dict[str, np.ndarray],
    split: str,
    mode: str,
) -> np.ndarray:
    parts = [arrays[f"hog_{split}"]]
    if mode in {"hog_geometry", "all"}:
        parts.append(arrays[f"geometry_{split}"])
    if mode == "all":
        parts.append(arrays[f"lbp_{split}"])
    return np.concatenate(parts, axis=1)


def main() -> int:
    args = parse_args()
    sequences = load_ckplus_catalog().expressed_sequences()
    required_cache_keys = {
        f"{feature}_{split}"
        for feature in ("hog", "lbp", "geometry")
        for split in ("train", "validation", "test")
    } | {
        f"labels_{split}"
        for split in ("train", "validation", "test")
    }
    if args.cache.is_file():
        loaded = np.load(args.cache, allow_pickle=False)
        if required_cache_keys.issubset(loaded.files):
            arrays = {key: loaded[key] for key in loaded.files}
        else:
            arrays = build_data(sequences)
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.cache, **arrays)
    else:
        arrays = build_data(sequences)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, **arrays)

    # If an older cache is absent, rebuild using explicit split slices.
    if not all(f"hog_{split}" in arrays for split in ("train", "validation", "test")):
        raise RuntimeError("特征缓存结构不完整，请删除缓存后重试")

    candidates = [
        ("linear", 0.01),
        ("linear", 0.1),
        ("linear", 1.0),
        ("rbf", 1.0),
        ("rbf", 5.0),
        ("rbf", 10.0),
    ]
    tuning_rows = []
    best = None
    validation_labels = arrays["labels_validation"]
    for mode in ("hog", "hog_geometry", "all"):
        train_x = feature_matrix(arrays, "train", mode)
        validation_x = feature_matrix(arrays, "validation", mode)
        for kernel, c_value in candidates:
            estimator = SVC(
                kernel=kernel,
                C=c_value,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            )
            estimator.fit(train_x, arrays["labels_train"])
            predicted = estimator.predict(validation_x)
            accuracy = float(accuracy_score(validation_labels, predicted))
            macro_f1 = float(
                f1_score(
                    validation_labels,
                    predicted,
                    average="macro",
                    zero_division=0,
                )
            )
            row = {
                "features": mode,
                "kernel": kernel,
                "C": c_value,
                "validation_accuracy": accuracy,
                "validation_macro_f1": macro_f1,
            }
            tuning_rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
            score = (macro_f1, accuracy)
            if best is None or score > best[0]:
                best = (score, mode, kernel, c_value)

    assert best is not None
    _, best_mode, best_kernel, best_c = best
    train_x = feature_matrix(arrays, "train", best_mode)
    validation_x = feature_matrix(arrays, "validation", best_mode)
    final_x = np.concatenate([train_x, validation_x], axis=0)
    final_y = np.concatenate(
        [arrays["labels_train"], arrays["labels_validation"]],
        axis=0,
    )
    final_estimator = SVC(
        kernel=best_kernel,
        C=best_c,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
        cache_size=1024,
    )
    final_estimator.fit(final_x, final_y)

    # The held-out test set is touched only for this final evaluation.
    test_x = feature_matrix(arrays, "test", best_mode)
    test_predictions = final_estimator.predict(test_x)
    test_metrics = evaluate(
        type(
            "TemporaryClassifier",
            (),
            {
                "estimator": final_estimator,
            },
        )(),
        test_x,
        arrays["labels_test"],
    )
    test_metrics["selected_by_validation"] = {
        "features": best_mode,
        "kernel": best_kernel,
        "C": best_c,
        "validation_accuracy": best[0][1],
        "validation_macro_f1": best[0][0],
    }
    test_metrics["tuning"] = tuning_rows

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": 1,
            "estimator": final_estimator,
            "classes": list(final_estimator.classes_),
            "metadata": {
                "feature_mode": best_mode,
                "kernel": best_kernel,
                "C": best_c,
                "split": "CK+ subject-level train+validation / test",
            },
        },
        args.model_path,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "tuning_metrics.json").write_text(
        json.dumps(test_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "selected": test_metrics["selected_by_validation"],
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
