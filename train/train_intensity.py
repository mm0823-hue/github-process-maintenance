"""Train a random-forest weak-intensity regressor on CK+ sequences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor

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
from src.features import extract_feature_vector
from src.intensity import pairwise_sorting_consistency, smooth_series
from src.preprocess import align_face_by_eyes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=Path,
        default=PROJECT_ROOT / "models" / "intensity_rf.pkl",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "results" / "intensity",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trees", type=int, default=160)
    return parser.parse_args()


def sequence_features(
    sequence: CkplusSequence,
) -> Tuple[np.ndarray, np.ndarray]:
    features: List[np.ndarray] = []
    targets: List[float] = []
    for index in range(sequence.frame_count):
        target = sequence.weak_intensity(index)
        landmarks = read_ckplus_landmarks(sequence, index)
        if target is None or landmarks is None:
            continue
        image = read_ckplus_image(sequence, index)
        box = (
            float(np.min(landmarks[:, 0])),
            float(np.min(landmarks[:, 1])),
            float(np.ptp(landmarks[:, 0])),
            float(np.ptp(landmarks[:, 1])),
        )
        aligned = align_face_by_eyes(image, landmarks, box).image
        features.append(
            extract_feature_vector(
                aligned,
                landmarks,
                face_box=box,
            ).vector
        )
        targets.append(float(target))
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def build_split_data(
    sequences: Sequence[CkplusSequence],
    subjects: set[str],
) -> Tuple[np.ndarray, np.ndarray]:
    all_features: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    for number, sequence in enumerate(
        [
            item
            for item in sequences
            if item.has_expression and item.subject in subjects
        ],
        start=1,
    ):
        features, targets = sequence_features(sequence)
        if features.size:
            all_features.append(features)
            all_targets.append(targets)
        print(
            f"intensity {number} {sequence.subject}/{sequence.sequence} "
            f"frames={len(targets)}"
        )
    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_targets, axis=0),
    )


def evaluate_sequences(
    estimator: RandomForestRegressor,
    sequences: Sequence[CkplusSequence],
    subjects: set[str],
) -> Dict[str, object]:
    rho_values: List[float] = []
    consistency_values: List[float] = []
    rows = []
    for sequence in sequences:
        if not sequence.has_expression or sequence.subject not in subjects:
            continue
        features, targets = sequence_features(sequence)
        if len(targets) < 2:
            continue
        predictions = estimator.predict(features)
        smoothed = smooth_series(predictions.tolist(), window=5)
        clean = np.asarray(
            [
                value if value is not None else predictions[index]
                for index, value in enumerate(smoothed)
            ],
            dtype=np.float64,
        )
        rho = float(spearmanr(targets, clean).statistic)
        consistency = pairwise_sorting_consistency(clean.tolist(), targets.tolist())
        if np.isfinite(rho):
            rho_values.append(rho)
        if consistency is not None:
            consistency_values.append(consistency)
        rows.append(
            {
                "subject": sequence.subject,
                "sequence": sequence.sequence,
                "emotion": sequence.emotion,
                "spearman": rho,
                "pairwise_consistency": consistency,
            }
        )
    return {
        "mean_spearman": (
            float(np.mean(rho_values)) if rho_values else None
        ),
        "sequence_count": len(rows),
        "mean_pairwise_consistency": (
            float(np.mean(consistency_values))
            if consistency_values
            else None
        ),
        "target": "weak sequence-position proxy, not measured AU intensity",
        "sequences": rows,
    }


def main() -> int:
    args = parse_args()
    expressed = load_ckplus_catalog().expressed_sequences()
    splits = assign_subject_splits(expressed, seed=args.seed)
    train_subjects = set(splits["train"])
    test_subjects = set(splits["test"])
    train_x, train_y = build_split_data(expressed, train_subjects)
    estimator = RandomForestRegressor(
        n_estimators=int(args.trees),
        max_depth=16,
        min_samples_leaf=4,
        random_state=args.seed,
        n_jobs=-1,
    )
    estimator.fit(train_x, train_y)
    metrics = evaluate_sequences(estimator, expressed, test_subjects)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "format_version": 1,
            "estimator": estimator,
            "features": "HOG + LBP + CK+ geometry",
            "weak_label": "sequence position",
        },
        args.model_path,
    )
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "intensity_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "mean_spearman": metrics["mean_spearman"],
                "sequence_count": metrics["sequence_count"],
                "model": str(args.model_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
