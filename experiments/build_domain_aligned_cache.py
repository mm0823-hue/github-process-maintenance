"""Build CK+ peak-frame features using the same dlib path as the web runtime."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ckplus import load_ckplus_catalog, read_ckplus_image
from src.face_pipeline import DlibFacePipeline
from src.preprocess import align_face_by_eyes
from train.train_classifier import peak_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "dlib_runtime_peak_frames.npz",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT
        / "experiments"
        / "results"
        / "domain_aligned_classifier"
        / "cache_manifest.json",
    )
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.is_file() and not args.rebuild:
        payload = np.load(args.output, allow_pickle=False)
        print(
            json.dumps(
                {
                    "status": "cache_exists",
                    "path": str(args.output),
                    "images": int(payload["aligned"].shape[0]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    started = time.perf_counter()
    pipeline = DlibFacePipeline()
    sequences = load_ckplus_catalog().expressed_sequences()
    subjects: List[str] = []
    sequence_ids: List[str] = []
    emotions: List[str] = []
    landmarks_rows: List[np.ndarray] = []
    aligned_rows: List[np.ndarray] = []
    methods: List[str] = []
    fallback_reasons: List[str] = []
    failures = []

    for number, sequence in enumerate(sequences, start=1):
        index = peak_index(sequence)
        try:
            image = read_ckplus_image(sequence, index)
            geometry = pipeline.analyze(image)
            if geometry.landmarks is None:
                raise ValueError("dlib 未返回 68 点")
            alignment = align_face_by_eyes(
                image,
                geometry.landmarks,
                geometry.box,
                output_size=160,
            )
            if float(np.std(alignment.image)) < 1.0:
                raise ValueError("dlib 对齐结果近似常数图像")
            subjects.append(sequence.subject)
            sequence_ids.append(sequence.sequence)
            emotions.append(str(sequence.emotion))
            landmarks_rows.append(
                np.asarray(geometry.landmarks, dtype=np.float32)
            )
            aligned_rows.append(alignment.image.astype(np.uint8))
            methods.append(alignment.method)
            fallback_reasons.append(alignment.fallback_reason or "")
            print(
                f"cache {number}/{len(sequences)} "
                f"{sequence.subject}/{sequence.sequence} {alignment.method}"
            )
        except Exception as exc:
            failures.append(
                {
                    "subject": sequence.subject,
                    "sequence": sequence.sequence,
                    "emotion": sequence.emotion,
                    "error": str(exc),
                }
            )
            print(
                f"FAILED {number}/{len(sequences)} "
                f"{sequence.subject}/{sequence.sequence}: {exc}"
            )

    if not aligned_rows:
        raise RuntimeError("没有生成任何 dlib 对齐样本")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        subjects=np.asarray(subjects),
        sequences=np.asarray(sequence_ids),
        emotions=np.asarray(emotions),
        landmarks=np.stack(landmarks_rows, axis=0),
        aligned=np.stack(aligned_rows, axis=0),
        alignment_methods=np.asarray(methods),
        fallback_reasons=np.asarray(fallback_reasons),
    )
    elapsed = time.perf_counter() - started
    manifest = {
        "cache": str(args.output),
        "requested_sequences": len(sequences),
        "cached_sequences": len(subjects),
        "failed_sequences": failures,
        "alignment_method_counts": {
            method: methods.count(method) for method in sorted(set(methods))
        },
        "fallback_count": sum(bool(reason) for reason in fallback_reasons),
        "elapsed_s": elapsed,
        "runtime_contract": {
            "detector": "dlib HOG+SVM",
            "landmarks": "dlib 68-point regression trees",
            "alignment": "eye-centre similarity transform",
            "interpolation": "bilinear",
        },
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
