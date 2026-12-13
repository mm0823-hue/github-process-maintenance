"""Read-only data access and export helpers for the web application."""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from PIL import Image, ImageOps
except Exception:  # Some local Python 3.7 builds have a broken Pillow DLL.
    Image = None
    ImageOps = None

try:
    import cv2
except Exception:
    cv2 = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CKPLUS_ZIP_CANDIDATES = (
    PROJECT_ROOT / "CK+" / "data" / "extended-cohn-kanade-images.zip",
    PROJECT_ROOT / "data" / "raw" / "extended-cohn-kanade-images.zip",
)
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"

IMAGE_KEYS = (
    "original",
    "face_box",
    "landmarks",
    "aligned_face",
    "final_annotation",
    "input_preview",
    "annotated",
)


def find_ckplus_zip() -> Optional[Path]:
    for candidate in CKPLUS_ZIP_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


def decode_image_bytes(content: bytes) -> np.ndarray:
    """Decode image bytes to an RGB NumPy array without writing a temp file."""
    if Image is not None:
        try:
            with Image.open(io.BytesIO(content)) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                return np.asarray(image)
        except Exception:
            pass

    if cv2 is not None:
        encoded = np.frombuffer(content, dtype=np.uint8)
        image_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image_bgr is not None:
            return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    raise ValueError("OpenCV 与 Pillow 均无法解码该图像。")


def _parse_ckplus_name(name: str) -> Optional[Tuple[str, str, str]]:
    if not name.lower().endswith((".png", ".jpg", ".jpeg")):
        return None
    parts = Path(name).parts
    if len(parts) < 4:
        return None
    subject, sequence = parts[-3], parts[-2]
    if not subject.startswith("S") or not sequence.isdigit():
        return None
    return subject, sequence, name


@lru_cache(maxsize=3)
def _ckplus_catalog(
    archive_path: str, modified_ns: int
) -> Tuple[Tuple[str, ...], Dict[str, Dict[str, Tuple[str, ...]]]]:
    del modified_ns  # Included only to invalidate the cache when the file changes.
    subjects: List[str] = []
    sequences: Dict[str, Dict[str, List[str]]] = {}
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            parsed = _parse_ckplus_name(name)
            if parsed is None:
                continue
            subject, sequence, image_name = parsed
            if subject not in sequences:
                subjects.append(subject)
                sequences[subject] = {}
            sequences[subject].setdefault(sequence, []).append(image_name)

    frozen: Dict[str, Dict[str, Tuple[str, ...]]] = {}
    for subject in subjects:
        frozen[subject] = {}
        for sequence, names in sequences[subject].items():
            frozen[subject][sequence] = tuple(sorted(names))
    return tuple(subjects), frozen


def get_ckplus_catalog() -> Tuple[List[str], Dict[str, Dict[str, Tuple[str, ...]]]]:
    archive_path = find_ckplus_zip()
    if archive_path is None:
        return [], {}
    subjects, sequences = _ckplus_catalog(
        str(archive_path), archive_path.stat().st_mtime_ns
    )
    return list(subjects), {
        subject: dict(sequence_map)
        for subject, sequence_map in sequences.items()
    }


def ckplus_frame_name(
    subject: str,
    sequence: str,
    position: str = "last",
) -> Tuple[Optional[str], int]:
    _, catalog = get_ckplus_catalog()
    frames = catalog.get(subject, {}).get(sequence, ())
    if not frames:
        return None, 0
    if position == "first":
        index = 0
    elif position == "middle":
        index = len(frames) // 2
    else:
        index = len(frames) - 1
    return frames[index], index + 1


def load_ckplus_frame(
    subject: str,
    sequence: str,
    position: str = "last",
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    archive_path = find_ckplus_zip()
    name, frame_number = ckplus_frame_name(subject, sequence, position)
    if archive_path is None or name is None:
        return None, {
            "subject": subject,
            "sequence": sequence,
            "frame": None,
            "path": None,
        }

    with zipfile.ZipFile(archive_path) as archive:
        content = archive.read(name)
    image = decode_image_bytes(content)
    return image, {
        "dataset": "CK+",
        "subject": subject,
        "sequence": sequence,
        "frame_number": frame_number,
        "frame_position": position,
        "archive_entry": name,
        "archive": archive_path.name,
    }


def scan_result_files() -> List[Path]:
    if not RESULTS_DIR.is_dir():
        return []
    extensions = {".json", ".csv", ".md"}
    preferred = {
        "current_model_metrics.json": 0,
        "domain_alignment_experiment.json": 1,
        "classifier_metrics.json": 2,
        "intensity_summary.json": 3,
        "intensity_metrics.json": 4,
        "temporal_ablation.json": 5,
        "ablation.csv": 6,
        "confusion_matrix.csv": 7,
        "tuning_metrics.json": 8,
    }
    return sorted(
        (
            path
            for path in RESULTS_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        ),
        key=lambda path: (
            preferred.get(path.name.lower(), 10),
            -path.stat().st_mtime,
            str(path).lower(),
        ),
    )


def read_result_file(path: Path, max_bytes: int = 8 * 1024 * 1024) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"结果文件超过 {max_bytes // 1024 // 1024} MB，未在页面展开。")
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return path.read_text(encoding="utf-8")


def _coerce_serializable(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return "<达到最大序列化深度>"
    if is_dataclass(value):
        value = asdict(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {
            "type": "ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {
            str(key): _coerce_serializable(item, depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_coerce_serializable(item, depth + 1) for item in value]
    return repr(value)


def result_json_bytes(result: Any) -> bytes:
    text = json.dumps(
        _coerce_serializable(result),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )
    return text.encode("utf-8")


def _encode_image(value: Any, quality: int = 92) -> Optional[bytes]:
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            value = decode_image_bytes(value)
        except Exception:
            return None
    try:
        array = np.asarray(value)
        if array.ndim not in (2, 3):
            return None
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating):
                array = np.clip(array, 0.0, 1.0) * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)

        if Image is not None:
            if array.ndim == 2:
                image = Image.fromarray(array, mode="L").convert("RGB")
            elif array.shape[2] in (3, 4):
                mode = "RGBA" if array.shape[2] == 4 else "RGB"
                image = Image.fromarray(array, mode=mode)
                if mode == "RGBA":
                    image = image.convert("RGB")
            else:
                return None
            output = io.BytesIO()
            image.save(output, format="PNG")
            return output.getvalue()

        if cv2 is None:
            return None
        if array.ndim == 2:
            image_bgr = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        elif array.shape[2] == 4:
            image_bgr = cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
        elif array.shape[2] == 3:
            image_bgr = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        else:
            return None
        success, encoded = cv2.imencode(".png", image_bgr)
        if not success:
            return None
        return encoded.tobytes()
    except Exception:
        return None


def image_export_zip(result: Any, filename_prefix: str) -> bytes:
    """Package JSON plus any visual outputs available in a normalized result."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            f"{filename_prefix}.json",
            result_json_bytes(result),
        )
        if is_dataclass(result):
            for key in IMAGE_KEYS:
                content = _encode_image(getattr(result, key, None))
                if content is not None:
                    archive.writestr(f"{key}.png", content)
    return output.getvalue()


def format_number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "未返回"
    if isinstance(value, bool):
        return "是" if value else "否"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "无效值"
    if abs(number - round(number)) < 1e-9 and abs(number) >= 10:
        return str(int(round(number)))
    return f"{number:.{digits}g}"
