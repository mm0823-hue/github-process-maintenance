"""Stable adapter for the algorithm implementation owned by the core module.

Preferred contract
------------------
Module: ``src.app_service`` (override with ``SPEECH_MIRROR_CORE_MODULE``)

Functions:
    service_info() -> dict
    analyze_image(image_rgb, context=None, progress_callback=None) -> dict
    analyze_video(video_path, progress_callback=None, sample_fps=2.0) -> dict

Return schemas are documented in ``web/CORE_CONTRACT.md``. The adapter does not
replace or reimplement any algorithm.
"""

from __future__ import annotations

import importlib
import inspect
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Mapping, Optional

from web.contracts import (
    ContractError,
    ImageAnalysis,
    TemporalAnalysis,
    normalize_image_analysis,
    normalize_temporal_analysis,
)

ProgressCallback = Callable[[float, str], None]

DEFAULT_MODULE_CANDIDATES = ("src.app_service", "src.core_api")

# TODO(core integration): keep this adapter boundary stable when the final
# pipeline module is named or its internal implementation changes.


class CoreUnavailable(RuntimeError):
    """The algorithm module has not been provided yet."""


class CoreCallError(RuntimeError):
    """The algorithm module exists but a required call failed."""


@dataclass
class CoreStatus:
    available: bool
    module_name: str
    detail: str
    service_info: Dict[str, Any]


def _candidate_modules() -> tuple:
    configured = os.environ.get("SPEECH_MIRROR_CORE_MODULE", "").strip()
    if configured:
        return (configured,)
    return DEFAULT_MODULE_CANDIDATES


def load_core() -> tuple:
    importlib.invalidate_caches()
    errors = []
    for name in _candidate_modules():
        try:
            module = importlib.import_module(name)
            return module, name
        except ModuleNotFoundError as exc:
            missing_name = getattr(exc, "name", "")
            if missing_name == name or name.startswith(f"{missing_name}."):
                errors.append(f"{name}: 未找到")
                continue
            errors.append(f"{name}: 依赖导入失败（{exc}）")
        except Exception as exc:  # Import-time failures must remain visible.
            errors.append(f"{name}: 导入失败（{exc}）")
    raise CoreUnavailable("；".join(errors) or "未配置核心模块")


def get_core_status() -> CoreStatus:
    try:
        module, name = load_core()
    except CoreUnavailable as exc:
        return CoreStatus(
            available=False,
            module_name=" / ".join(_candidate_modules()),
            detail=str(exc),
            service_info={},
        )

    info: Dict[str, Any] = {}
    if callable(getattr(module, "service_info", None)):
        try:
            value = module.service_info()
            if isinstance(value, Mapping):
                info = dict(value)
        except Exception as exc:
            info = {"service_info_error": str(exc)}

    required = ["analyze_image", "analyze_video"]
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        return CoreStatus(
            available=False,
            module_name=name,
            detail="缺少接口：" + ", ".join(missing),
            service_info=info,
        )

    return CoreStatus(
        available=True,
        module_name=name,
        detail="图片与视频接口已加载",
        service_info=info,
    )


def _call_with_optional_argument(
    function: Callable[..., Any],
    argument_name: str,
    value: Any,
    kwargs: Dict[str, Any],
) -> Any:
    """Pass an optional keyword only when the core function accepts it."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        kwargs[argument_name] = value
        return function(**kwargs)

    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if argument_name in signature.parameters or accepts_kwargs:
        kwargs[argument_name] = value
    return function(**kwargs)


def analyze_image(
    image_rgb: Any,
    context: Optional[Mapping[str, Any]] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> ImageAnalysis:
    module, _ = load_core()
    function = getattr(module, "analyze_image", None)
    if not callable(function):
        raise CoreUnavailable("核心模块缺少 analyze_image(image_rgb, ...)。")

    started = time.perf_counter()
    try:
        if progress_callback:
            progress_callback(0.05, "读取输入与检查格式")
        payload = _call_with_optional_argument(
            function,
            "progress_callback",
            progress_callback,
            {
                "image_rgb": image_rgb,
                "context": dict(context or {}),
            },
        )
        analysis = normalize_image_analysis(payload, original=image_rgb)
    except ContractError:
        raise
    except Exception as exc:
        raise CoreCallError(f"图片分析失败：{exc}") from exc

    if progress_callback:
        progress_callback(1.0, "结果整理完成")
    if analysis.elapsed_s is None:
        analysis.elapsed_s = time.perf_counter() - started
    return analysis


def analyze_video(
    video_path: Path,
    sample_fps: float = 2.0,
    progress_callback: Optional[ProgressCallback] = None,
) -> TemporalAnalysis:
    module, _ = load_core()
    function = getattr(module, "analyze_video", None)
    if not callable(function):
        raise CoreUnavailable("核心模块缺少 analyze_video(video_path, ...)。")

    started = time.perf_counter()
    try:
        if progress_callback:
            progress_callback(0.02, "检查视频并准备抽帧")
        payload = _call_with_optional_argument(
            function,
            "progress_callback",
            progress_callback,
            {
                "video_path": Path(video_path),
                "sample_fps": float(sample_fps),
            },
        )
        analysis = normalize_temporal_analysis(payload)
    except ContractError:
        raise
    except Exception as exc:
        raise CoreCallError(f"视频分析失败：{exc}") from exc

    if progress_callback:
        progress_callback(1.0, "时间轴与摘要整理完成")
    if analysis.elapsed_s is None:
        analysis.elapsed_s = time.perf_counter() - started
    return analysis
