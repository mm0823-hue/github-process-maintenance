"""Validation-only classifier feature/scaling ablation with one final test."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Dict, Tuple

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train.train_classifier import evaluate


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
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "classifier_improvement",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "expression_svm.pkl",
    )
    return parser.parse_args()


def matrix(data, split: str, mode: str) -> np.ndarray:
    parts = [data[f"hog_{split}"]]
    if mode in {"hog_geometry", "all"}:
        parts.append(data[f"geometry_{split}"])
    if mode == "all":
        parts.append(data[f"lbp_{split}"])
    return np.concatenate(parts, axis=1)


def candidates() -> Dict[str, Callable[[], object]]:
    variants: Dict[str, Callable[[], object]] = {}
    for mode in ("hog_geometry", "all"):
        variants[f"{mode}__baseline_rbf_c10"] = lambda: SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        )
        for c_value in (1.0, 3.0, 10.0, 30.0):
            variants[f"{mode}__standard_rbf_c{c_value:g}"] = (
                lambda c=c_value: Pipeline(
                    [
                        ("scale", StandardScaler()),
                        (
                            "svm",
                            SVC(
                                kernel="rbf",
                                C=c,
                                gamma="scale",
                                class_weight="balanced",
                                probability=True,
                                random_state=42,
                            ),
                        ),
                    ]
                )
            )
        for c_value in (3.0, 10.0):
            variants[f"{mode}__l2normalize_rbf_c{c_value:g}"] = (
                lambda c=c_value: Pipeline(
                    [
                        ("normalize", Normalizer(norm="l2")),
                        (
                            "svm",
                            SVC(
                                kernel="rbf",
                                C=c,
                                gamma="scale",
                                class_weight="balanced",
                                probability=True,
                                random_state=42,
                            ),
                        ),
                    ]
                )
            )
        for components in (64, 128, 256):
            variants[f"{mode}__pca{components}_rbf_c10"] = (
                lambda n=components: Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("pca", PCA(n_components=n, random_state=42)),
                        (
                            "svm",
                            SVC(
                                kernel="rbf",
                                C=10.0,
                                gamma="scale",
                                class_weight="balanced",
                                probability=True,
                                random_state=42,
                            ),
                        ),
                    ]
                )
            )
        for k_value in (512, 1500):
            variants[f"{mode}__select{k_value}_rbf_c10"] = (
                lambda k=k_value: Pipeline(
                    [
                        ("select", SelectKBest(f_classif, k=k)),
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
                            ),
                        ),
                    ]
                )
            )
    return variants


def main() -> int:
    args = parse_args()
    data = np.load(args.cache, allow_pickle=False)
    train_labels = data["labels_train"]
    validation_labels = data["labels_validation"]
    test_labels = data["labels_test"]
    rows = []
    best = None
    for name, factory in candidates().items():
        mode = name.split("__", 1)[0]
        train_x = matrix(data, "train", mode)
        validation_x = matrix(data, "validation", mode)
        estimator = factory()
        estimator.fit(train_x, train_labels)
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
            "variant": name,
            "feature_mode": mode,
            "validation_accuracy": accuracy,
            "validation_macro_f1": macro_f1,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        score = (macro_f1, accuracy)
        if best is None or score > best[0]:
            best = (score, name, mode, factory())

    assert best is not None
    baseline = next(
        row
        for row in rows
        if row["variant"] == "hog_geometry__baseline_rbf_c10"
    )
    best_variant = next(row for row in rows if row["variant"] == best[1])
    improved = (
        float(best_variant["validation_macro_f1"])
        > float(baseline["validation_macro_f1"]) + 0.005
    )
    payload = {
        "selection_protocol": "validation Macro-F1, then one final test evaluation",
        "baseline_validation": baseline,
        "selected_validation": best_variant,
        "improved_over_baseline": improved,
        "validation_variants": rows,
    }

    if improved:
        selected_mode = best[2]
        train_x = matrix(data, "train", selected_mode)
        validation_x = matrix(data, "validation", selected_mode)
        combined_x = np.concatenate([train_x, validation_x], axis=0)
        combined_y = np.concatenate([train_labels, validation_labels], axis=0)
        estimator = best[3]
        estimator.fit(combined_x, combined_y)
        test_x = matrix(data, "test", selected_mode)
        test_metrics = evaluate(
            type("TemporaryClassifier", (), {"estimator": estimator})(),
            test_x,
            test_labels,
        )
        payload["final_test"] = test_metrics
        args.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "format_version": 1,
                "estimator": estimator,
                "classes": [str(value) for value in estimator.classes_],
                "metadata": {
                    "feature_mode": selected_mode,
                    "variant": best[1],
                    "split": "CK+ subject-level train+validation / test",
                },
            },
            args.model_path,
        )
        current_dir = PROJECT_ROOT / "experiments" / "results" / "classifier"
        current_dir.mkdir(parents=True, exist_ok=True)
        (current_dir / "current_model_metrics.json").write_text(
            json.dumps(
                {
                    "model_metadata": {
                        "feature_mode": selected_mode,
                        "variant": best[1],
                    },
                    "test": test_metrics,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        with (current_dir / "current_confusion_matrix.csv").open(
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["true\\predicted", *test_metrics["labels"]])
            for label, row in zip(
                test_metrics["labels"],
                test_metrics["confusion_matrix"],
            ):
                writer.writerow([label, *row])
    else:
        payload["final_test"] = (
            "not evaluated because validation did not improve over the existing model"
        )

    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "classifier_improvement.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "baseline_validation": baseline,
                "selected_validation": best_variant,
                "improved_over_baseline": improved,
                "final_test": payload["final_test"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
