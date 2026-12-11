"""Proxy temporal ablation on CK+ test sequences.

The CK+ weak target is sequence position, not a human event annotation. These
metrics therefore evaluate low-state agreement and curve stability, not event
Precision/Recall/F1 on self-recorded speech video.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ckplus import (
    CkplusSequence,
    assign_subject_splits,
    load_ckplus_catalog,
)
from src.intensity import smooth_series
from train.train_intensity import sequence_features

THRESHOLD = 0.25
SMOOTH_WINDOW = 5
BASELINE_FRACTION = 0.20
FOREST_CONFIDENCE_FLOOR = 0.35


def personal_baseline_curve(values: np.ndarray) -> np.ndarray:
    count = max(1, int(round(len(values) * BASELINE_FRACTION)))
    calibration = values[:count]
    center = float(np.median(calibration))
    span = max(0.15, 1.0 - center)
    return np.clip((values - center) / span, 0.0, 1.0)


def reliability_gate(
    values: np.ndarray,
    forest_std: np.ndarray,
) -> np.ndarray:
    output = values.copy()
    confidence = np.clip(1.0 - 4.0 * forest_std, 0.0, 1.0)
    reliable = confidence >= FOREST_CONFIDENCE_FLOOR
    previous = float(values[0]) if len(values) else 0.0
    for index in range(len(values)):
        if reliable[index]:
            previous = float(output[index])
        else:
            output[index] = previous
    return output


def state_metrics(predicted: np.ndarray, target: np.ndarray) -> Dict[str, float]:
    predicted_low = predicted < THRESHOLD
    target_low = target < THRESHOLD
    return {
        "low_state_f1": float(
            f1_score(target_low, predicted_low, zero_division=0)
        ),
        "state_switches": float(
            int(np.sum(predicted_low[1:] != predicted_low[:-1]))
        ),
        "low_state_ratio": float(np.mean(predicted_low)),
    }


def rho(predicted: np.ndarray, target: np.ndarray) -> Optional[float]:
    value = float(spearmanr(predicted, target).statistic)
    return value if math.isfinite(value) else None


def main() -> int:
    model_path = PROJECT_ROOT / "models" / "intensity_rf.pkl"
    payload = joblib.load(model_path)
    estimator = payload["estimator"]
    expressed = load_ckplus_catalog().expressed_sequences()
    splits = assign_subject_splits(expressed, seed=42)
    test_subjects = set(splits["test"])
    selected: Sequence[CkplusSequence] = [
        item
        for item in expressed
        if item.subject in test_subjects
    ]

    names = (
        "fixed_raw",
        "fixed_smoothed",
        "personal_baseline",
        "baseline_reliability_gated",
    )
    accumulators: Dict[str, Dict[str, List[float]]] = {
        name: {"spearman": [], "low_state_f1": [], "state_switches": []}
        for name in names
    }
    rows: List[Dict[str, object]] = []
    reliable_ratios: List[float] = []
    for number, sequence in enumerate(selected, start=1):
        features, target = sequence_features(sequence)
        tree_predictions = np.stack(
            [tree.predict(features) for tree in estimator.estimators_],
            axis=0,
        )
        raw = np.clip(tree_predictions.mean(axis=0), 0.0, 1.0)
        forest_std = tree_predictions.std(axis=0)
        smoothed = np.asarray(
            [
                raw[index] if value is None else value
                for index, value in enumerate(
                    smooth_series(raw.tolist(), window=SMOOTH_WINDOW)
                )
            ],
            dtype=np.float64,
        )
        normalized = personal_baseline_curve(smoothed)
        gated = reliability_gate(normalized, forest_std)
        variants = {
            "fixed_raw": raw,
            "fixed_smoothed": smoothed,
            "personal_baseline": normalized,
            "baseline_reliability_gated": gated,
        }
        confidence = np.clip(1.0 - 4.0 * forest_std, 0.0, 1.0)
        reliable_ratio = float(np.mean(confidence >= FOREST_CONFIDENCE_FLOOR))
        reliable_ratios.append(reliable_ratio)
        for name, values in variants.items():
            metrics = state_metrics(values, target)
            value_rho = rho(values, target)
            if value_rho is not None:
                accumulators[name]["spearman"].append(value_rho)
            accumulators[name]["low_state_f1"].append(metrics["low_state_f1"])
            accumulators[name]["state_switches"].append(metrics["state_switches"])
            rows.append(
                {
                    "subject": sequence.subject,
                    "sequence": sequence.sequence,
                    "emotion": sequence.emotion,
                    "variant": name,
                    "spearman": value_rho,
                    **metrics,
                    "reliable_frame_ratio": reliable_ratio,
                }
            )
        print(
            f"ablation {number}/{len(selected)} "
            f"{sequence.subject}/{sequence.sequence}"
        )

    summary = {
        "scope": (
            "CK+ weak-position proxy only; low-state F1 is frame-level and "
            "is not speech-event F1"
        ),
        "threshold": THRESHOLD,
        "smooth_window": SMOOTH_WINDOW,
        "baseline_fraction": BASELINE_FRACTION,
        "forest_confidence_floor": FOREST_CONFIDENCE_FLOOR,
        "sequence_count": len(selected),
        "mean_reliable_frame_ratio": float(np.mean(reliable_ratios)),
        "variants": {},
    }
    for name, values in accumulators.items():
        summary["variants"][name] = {
            "finite_spearman_count": len(values["spearman"]),
            "mean_spearman": (
                float(np.mean(values["spearman"]))
                if values["spearman"]
                else None
            ),
            "median_spearman": (
                float(statistics.median(values["spearman"]))
                if values["spearman"]
                else None
            ),
            "mean_low_state_f1": float(np.mean(values["low_state_f1"])),
            "mean_state_switches": float(
                np.mean(values["state_switches"])
            ),
        }

    output_dir = PROJECT_ROOT / "experiments" / "results" / "temporal_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "temporal_ablation.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "sequence_variants.csv").open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
