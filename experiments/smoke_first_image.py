"""Reproduce the first CK+ image detection, landmarks, alignment, and JSON."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_service import analyze_image
from src.ckplus import (
    load_ckplus_catalog,
    read_ckplus_facs,
    read_ckplus_image,
    read_ckplus_landmarks,
)
from src.face_pipeline import DlibFacePipeline, draw_face_box, draw_landmarks
from src.intensity import facs_intensity
from src.io_utils import write_image_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default=None)
    parser.add_argument("--sequence", default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "first_ckplus_image",
    )
    return parser.parse_args()


def json_ready(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def main() -> int:
    args = parse_args()
    catalog = load_ckplus_catalog()
    sequences = catalog.expressed_sequences()
    sequence = next(
        (
            item
            for item in sequences
            if (args.subject is None or item.subject == args.subject)
            and (args.sequence is None or item.sequence == args.sequence)
        ),
        None,
    )
    if sequence is None:
        raise SystemExit("未找到符合条件的 CK+ 表情序列")

    frame_index = sequence.frame_count - 1
    image = read_ckplus_image(sequence, frame_index)
    supplied_landmarks = read_ckplus_landmarks(sequence, frame_index)
    started = time.perf_counter()
    result = analyze_image(image)
    elapsed = time.perf_counter() - started
    runtime_face = result["meta"]["face"]
    if runtime_face is None or not runtime_face["landmarks_available"]:
        raise RuntimeError(f"首图管线失败：{result['meta']['face_error']}")
    prediction = result["prediction"]
    if prediction.get("label") != prediction.get("top_label"):
        raise RuntimeError("接口错误：label 与 top_label 不一致")
    expected_status = (
        "uncertain"
        if prediction.get("uncertain")
        else "confident"
    )
    if prediction.get("classification_status") != expected_status:
        raise RuntimeError("接口错误：classification_status 与 uncertain 不一致")
    if prediction.get("label") not in prediction.get("probabilities", {}):
        raise RuntimeError("接口错误：首选类别不在七类概率中")
    aligned_face = result["visuals"]["aligned_face"]
    if aligned_face is None or float(np.std(aligned_face)) < 1.0:
        raise RuntimeError("对齐人脸为空或近似常数图像")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_image_rgb(args.output_dir / "01_face_box.png", result["visuals"]["face_box"])
    write_image_rgb(args.output_dir / "02_landmarks.png", result["visuals"]["landmarks"])
    write_image_rgb(
        args.output_dir / "03_aligned_face.png",
        result["visuals"]["aligned_face"],
    )

    pipeline = DlibFacePipeline()
    geometry = pipeline.analyze(image)
    assert geometry.landmarks is not None
    if supplied_landmarks is not None:
        interocular = float(
            np.linalg.norm(
                supplied_landmarks[36:42].mean(0)
                - supplied_landmarks[42:48].mean(0)
            )
        )
        point_error = float(
            np.mean(
                np.linalg.norm(geometry.landmarks - supplied_landmarks, axis=1)
            )
            / max(1.0, interocular)
        )
    else:
        interocular = None
        point_error = None

    facs = read_ckplus_facs(sequence)
    report = {
        "dataset": "CK+",
        "subject": sequence.subject,
        "sequence": sequence.sequence,
        "emotion": sequence.emotion,
        "label_id": sequence.label_id,
        "frame_index": frame_index,
        "archive_entry": sequence.image_members[frame_index],
        "image_shape": list(image.shape),
        "weak_intensity_target": sequence.weak_intensity(frame_index),
        "facs": facs,
        "facs_proxy_intensity": facs_intensity(facs),
        "face": runtime_face,
        "alignment": {
            "method": result["meta"]["alignment_method"],
            "fallback_reason": result["meta"]["alignment_fallback_reason"],
            "matrix": result["meta"]["alignment_matrix"],
            "interpolation": result["meta"]["interpolation"],
        },
        "quality": result["quality"],
        "reliability": result["reliability"],
        "prediction": result["prediction"],
        "intensity": result["intensity"],
        "classifier_status": result["meta"]["classifier_status"],
        "landmark_normalized_mean_error_vs_ckplus": point_error,
        "interocular_distance_px": interocular,
        "elapsed_s": elapsed,
        "outputs": {
            "face_box": "01_face_box.png",
            "landmarks": "02_landmarks.png",
            "aligned_face": "03_aligned_face.png",
        },
    }
    (args.output_dir / "result.json").write_text(
        json.dumps(json_ready(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(json_ready(report), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
