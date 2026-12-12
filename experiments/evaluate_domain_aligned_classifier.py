"""Validation-only CK+ domain-alignment and enhanced-geometry experiment."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ckplus import assign_subject_splits, load_ckplus_catalog
from src.constants import EMOTION_CLASSES, PROJECT_ROOT as ROOT
from src.features import extract_feature_vector
from train.train_classifier import evaluate

FOCUS_CLASSES = ("happy", "disgust", "surprise")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--aligned-cache",
        type=Path,
        default=ROOT / "data" / "processed" / "dlib_runtime_peak_frames.npz",
    )
    parser.add_argument(
        "--feature-cache",
        type=Path,
        default=ROOT / "data" / "processed" / "dlib_runtime_features.npz",
    )
    parser.add_argument(
        "--supplied-cache",
        type=Path,
        default=ROOT
        / "experiments"
        / "results"
        / "classifier_tuning_features.npz",
    )
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        default=ROOT
        / "experiments"
        / "results"
        / "baseline_classifier_20261212"
        / "current_model_metrics.json",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT
        / "experiments"
        / "results"
        / "domain_aligned_classifier",
    )
    parser.add_argument(
        "--candidate-model",
        type=Path,
        default=ROOT / "models" / "expression_svm_domain_aligned.pkl",
    )
    parser.add_argument(
        "--deploy-model",
        type=Path,
        default=ROOT / "models" / "expression_svm.pkl",
    )
    parser.add_argument(
        "--current-metrics",
        type=Path,
        default=ROOT
        / "experiments"
        / "results"
        / "classifier"
        / "current_model_metrics.json",
    )
    return parser.parse_args()


def classifier_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("select", SelectKBest(f_classif, k=512)),
            ("scale", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=42,
                    cache_size=1024,
                ),
            ),
        ]
    )


def supplied_matrix(cache, split: str) -> np.ndarray:
    return np.concatenate(
        [
            cache[f"hog_{split}"],
            cache[f"geometry_{split}"],
        ],
        axis=1,
    )


def build_domain_features(
    aligned_cache: Path,
    output_cache: Path,
) -> Dict[str, np.ndarray]:
    archive = np.load(aligned_cache, allow_pickle=False)
    # Load compressed members once. Repeated random reads from NpzFile can
    # hit an EOF on some Windows/NumPy combinations.
    data = {
        key: np.asarray(archive[key])
        for key in archive.files
    }
    archive.close()
    catalog = load_ckplus_catalog()
    splits = assign_subject_splits(catalog.expressed_sequences(), seed=42)
    subject_to_split = {
        subject: split
        for split in ("train", "validation", "test")
        for subject in splits[split]
    }
    configs = {
        "dlib_basic_standard": {
            "geometry_mode": "basic",
            "image_size": 128,
            "pixels_per_cell": (8, 8),
        },
        "dlib_enhanced_standard": {
            "geometry_mode": "enhanced",
            "image_size": 128,
            "pixels_per_cell": (8, 8),
        },
        "dlib_enhanced_coarse": {
            "geometry_mode": "enhanced",
            "image_size": 160,
            "pixels_per_cell": (16, 16),
        },
    }
    arrays: Dict[str, list] = {}
    labels = {split: [] for split in ("train", "validation", "test")}
    for offset, subject in enumerate(data["subjects"].tolist()):
        split = subject_to_split[subject]
        labels[split].append(str(data["emotions"][offset]))
        image = data["aligned"][offset]
        landmarks = data["landmarks"][offset]
        for name, config in configs.items():
            bundle = extract_feature_vector(
                image,
                landmarks,
                include_lbp=True,
                include_geometry=True,
                image_size=config["image_size"],
                hog_pixels_per_cell=config["pixels_per_cell"],
                geometry_mode=config["geometry_mode"],
            )
            geometry = bundle.vector[
                bundle.hog_length + bundle.lbp_length :
            ]
            matrix = np.concatenate(
                [bundle.vector[: bundle.hog_length], geometry]
            ).astype(np.float32)
            arrays.setdefault(f"{name}_{split}", []).append(matrix)
        print(
            f"features {offset + 1}/{len(data['subjects'])} "
            f"{subject}/{data['sequences'][offset]}"
        )

    packed = {
        key: np.stack(value, axis=0)
        for key, value in arrays.items()
    }
    for split, values in labels.items():
        packed[f"labels_{split}"] = np.asarray(values)
    output_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_cache, **packed)
    return packed


def class_metrics(labels, predicted) -> Dict[str, object]:
    matrix = confusion_matrix(labels, predicted, labels=list(EMOTION_CLASSES))
    per_class = {}
    for index, label in enumerate(EMOTION_CLASSES):
        support = float(matrix[index].sum())
        recall = (
            float(matrix[index, index] / support) if support else None
        )
        per_class[label] = {"support": support, "recall": recall}
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(
            f1_score(labels, predicted, average="macro", zero_division=0)
        ),
        "per_class": per_class,
        "focus_recall": {
            name: per_class[name]["recall"] for name in FOCUS_CLASSES
        },
        "confusion_matrix": matrix.tolist(),
        "labels": list(EMOTION_CLASSES),
    }


def write_confusion(path: Path, metrics: Dict[str, object]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\predicted", *EMOTION_CLASSES])
        for label, row in zip(
            EMOTION_CLASSES,
            metrics["confusion_matrix"],
        ):
            writer.writerow([label, *row])


def main() -> int:
    args = parse_args()
    started = time.perf_counter()
    if args.feature_cache.is_file():
        loaded = np.load(args.feature_cache, allow_pickle=False)
        domain = {key: loaded[key] for key in loaded.files}
    else:
        domain = build_domain_features(args.aligned_cache, args.feature_cache)
    supplied = np.load(args.supplied_cache, allow_pickle=False)

    baseline_estimator = classifier_pipeline()
    baseline_estimator.fit(
        supplied_matrix(supplied, "train"),
        supplied["labels_train"],
    )
    baseline_validation_predictions = baseline_estimator.predict(
        supplied_matrix(supplied, "validation")
    )
    baseline_validation = class_metrics(
        supplied["labels_validation"],
        baseline_validation_predictions,
    )
    baseline_validation["variant"] = "ckplus_supplied_landmarks_selected512"
    baseline_validation["domain"] = "CK+ supplied 68 points"

    validation_rows = [baseline_validation]
    fitted = {
        baseline_validation["variant"]: baseline_estimator,
    }
    for name in (
        "dlib_basic_standard",
        "dlib_enhanced_standard",
        "dlib_enhanced_coarse",
    ):
        estimator = classifier_pipeline()
        estimator.fit(
            domain[f"{name}_train"],
            domain["labels_train"],
        )
        predictions = estimator.predict(domain[f"{name}_validation"])
        metrics = class_metrics(domain["labels_validation"], predictions)
        metrics["variant"] = name
        metrics["domain"] = (
            "CK+ image -> dlib HOG detector -> dlib 68 points -> eye alignment"
        )
        validation_rows.append(metrics)
        fitted[name] = estimator
        print(
            f"{name}: val_acc={metrics['accuracy']:.4f} "
            f"val_f1={metrics['macro_f1']:.4f} "
            f"focus={metrics['focus_recall']}"
        )

    best = max(
        validation_rows,
        key=lambda row: (row["macro_f1"], row["accuracy"]),
    )
    improved = (
        best["variant"] != baseline_validation["variant"]
        and best["macro_f1"] > baseline_validation["macro_f1"] + 0.005
    )
    result = {
        "protocol": (
            "Select only on validation Macro-F1; evaluate the held-out test "
            "once only after selection."
        ),
        "baseline_reference": {
            "variant": "ckplus_supplied_landmarks_selected512",
            "historical_test_accuracy": 0.4,
            "historical_test_macro_f1": 0.24561135458968275,
        },
        "validation_variants": validation_rows,
        "selected_validation": best,
        "improved_over_validation_baseline": improved,
    }

    if improved:
        name = str(best["variant"])
        selected_estimator = classifier_pipeline()
        selected_estimator.fit(
            np.concatenate(
                [domain[f"{name}_train"], domain[f"{name}_validation"]],
                axis=0,
            ),
            np.concatenate(
                [domain["labels_train"], domain["labels_validation"]],
            ),
        )
        test_predictions = selected_estimator.predict(domain[f"{name}_test"])
        test_metrics = class_metrics(
            domain["labels_test"],
            test_predictions,
        )
        payload = {
            "format_version": 2,
            "estimator": selected_estimator,
            "classes": [str(value) for value in selected_estimator.classes_],
            "metadata": {
                "feature_mode": "hog_geometry",
                "geometry_mode": (
                    "enhanced" if "enhanced" in name else "basic"
                ),
                "image_size": 160 if "coarse" in name else 128,
                "hog": {
                    "orientations": 9,
                    "pixels_per_cell": (
                        [16, 16] if "coarse" in name else [8, 8]
                    ),
                    "cells_per_block": [2, 2],
                },
                "variant": name,
                "training_domain": "CK+ dlib 68-point runtime alignment",
                "split": "CK+ subject-level train+validation / test",
            },
        }
        args.candidate_model.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(payload, args.candidate_model)
        shutil.copy2(args.candidate_model, args.deploy_model)
        result["selected_test"] = test_metrics
        result["deployed_model"] = str(args.deploy_model)
        result["candidate_model"] = str(args.candidate_model)
        current_payload = {
            "model_metadata": payload["metadata"],
            "test": test_metrics,
            "source_experiment": str(
                args.results_dir / "domain_alignment_experiment.json"
            ),
            "baseline_metrics": str(args.baseline_metrics),
        }
        args.current_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.current_metrics.write_text(
            json.dumps(current_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        result["current_metrics"] = str(args.current_metrics)
        args.results_dir.mkdir(parents=True, exist_ok=True)
        write_confusion(
            args.results_dir / "selected_test_confusion_matrix.csv",
            test_metrics,
        )
    else:
        result["selected_test"] = (
            "not evaluated because validation did not improve over baseline"
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / "validation_variants.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "variant",
                "domain",
                "validation_accuracy",
                "validation_macro_f1",
                "happy_recall",
                "disgust_recall",
                "surprise_recall",
            ]
        )
        for row in validation_rows:
            writer.writerow(
                [
                    row["variant"],
                    row["domain"],
                    row["accuracy"],
                    row["macro_f1"],
                    row["focus_recall"]["happy"],
                    row["focus_recall"]["disgust"],
                    row["focus_recall"]["surprise"],
                ]
            )
    result["elapsed_s"] = time.perf_counter() - started
    (args.results_dir / "domain_alignment_experiment.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
