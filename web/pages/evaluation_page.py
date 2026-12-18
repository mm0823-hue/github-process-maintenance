"""CK+ evaluation and experiment artifact browser."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import pandas as pd
import streamlit as st

from web.components import info_note, metric_card, missing_box, section_title
from web.data import (
    RESULTS_DIR,
    find_ckplus_zip,
    format_number,
    get_ckplus_catalog,
    read_result_file,
    scan_result_files,
)

INTENSITY_SUMMARY_PATH = RESULTS_DIR / "intensity" / "intensity_summary.json"
INTENSITY_DETAILS_PATH = RESULTS_DIR / "intensity" / "intensity_metrics.json"


def _intensity_metric_items(payload: Dict[str, Any]) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []

    finite_count = payload.get("finite_spearman_count")
    sequence_count = payload.get("sequence_count")
    if finite_count is not None and sequence_count is not None:
        items.append(
            (
                "有效测试序列",
                f"{int(finite_count)} / {int(sequence_count)}",
                "全部序列均可计算排序相关",
            )
        )
    elif sequence_count is not None:
        items.append(
            (
                "测试序列",
                str(int(sequence_count)),
                "按受试者隔离的CK+测试序列",
            )
        )

    mean_spearman = payload.get("mean_spearman")
    if mean_spearman is not None:
        items.append(
            (
                "平均 Spearman",
                format_number(mean_spearman, digits=5),
                "主指标：序列排序一致性",
            )
        )

    median_spearman = payload.get("median_spearman")
    if median_spearman is not None:
        items.append(
            (
                "中位数 Spearman",
                format_number(median_spearman, digits=5),
                "多数序列的排序水平",
            )
        )

    min_spearman = payload.get("min_spearman")
    if min_spearman is not None:
        items.append(
            (
                "最差序列",
                format_number(min_spearman, digits=5),
                "负值表示与序列弱标签反向",
            )
        )

    max_spearman = payload.get("max_spearman")
    if max_spearman is not None:
        items.append(
            (
                "最好序列",
                format_number(max_spearman, digits=5),
                "理想匹配的参考边界",
            )
        )

    pairwise = payload.get("mean_pairwise_consistency")
    if pairwise is not None:
        items.append(
            (
                "成对排序一致率",
                format_number(pairwise, digits=5),
                "可比较帧对中，高低顺序一致的比例",
            )
        )
    return items


def _load_intensity_overview() -> Optional[Dict[str, Any]]:
    if not INTENSITY_SUMMARY_PATH.is_file():
        return None
    summary = read_result_file(INTENSITY_SUMMARY_PATH)
    if not isinstance(summary, dict):
        return None
    combined = dict(summary)
    if INTENSITY_DETAILS_PATH.is_file():
        details = read_result_file(INTENSITY_DETAILS_PATH)
        if isinstance(details, dict):
            combined = {**details, **summary}
    return combined


def _render_intensity_summary(payload: Dict[str, Any]) -> bool:
    items = _intensity_metric_items(payload)
    if not items:
        return False

    for offset in range(0, len(items), 3):
        row_items = items[offset : offset + 3]
        columns = st.columns(len(row_items))
        for column, (label, value, note) in zip(columns, row_items):
            with column:
                metric_card(label, value, note)

    st.caption(
        "评价目标为CK+序列位置弱标签，只衡量预测强度的排序一致性，"
        "不代表人工逐帧强度真值或心理状态。"
    )

    sequences = payload.get("sequences")
    if isinstance(sequences, list) and sequences:
        with st.expander("查看测试集逐序列结果"):
            frame = pd.DataFrame(sequences)
            frame = frame.rename(
                columns={
                    "subject": "受试者",
                    "sequence": "序列",
                    "emotion": "表情",
                    "spearman": "Spearman",
                    "pairwise_consistency": "成对一致率",
                }
            )
            st.dataframe(
                frame,
                hide_index=True,
                width="stretch",
                alt="CK+测试集逐序列强度排序评价结果",
            )
    return True


def _walk(value: Any) -> Iterable[Tuple[str, Any]]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key), item
            yield from _walk(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item)


def _find_first(payload: Any, names: Tuple[str, ...]) -> Any:
    wanted = {name.lower() for name in names}
    for key, value in _walk(payload):
        if key.lower() in wanted:
            return value
    return None


def _show_metric_group(
    title: str,
    payload: Any,
    definitions: Tuple[Tuple[str, Tuple[str, ...], str], ...],
) -> bool:
    values = []
    for label, aliases, note in definitions:
        value = _find_first(payload, aliases)
        if value is not None:
            values.append((label, value, note))
    if not values:
        return False
    st.markdown(f"**{title}**")
    columns = st.columns(min(len(values), 3))
    for index, (label, value, note) in enumerate(values):
        with columns[index % len(columns)]:
            metric_card(label, format_number(value), note)
    return True


def _render_domain_alignment_experiment(payload: Dict[str, Any]) -> bool:
    if "validation_variants" not in payload or "selected_test" not in payload:
        return False

    protocol = str(payload.get("protocol", ""))
    if protocol:
        info_note(protocol)

    baseline = payload.get("baseline_reference", {})
    if isinstance(baseline, dict):
        st.caption(
            "历史基线："
            f"Accuracy {format_number(baseline.get('historical_test_accuracy'))} · "
            f"Macro-F1 {format_number(baseline.get('historical_test_macro_f1'))}"
        )

    variants = payload.get("validation_variants", [])
    if isinstance(variants, list) and variants:
        st.markdown("**验证集候选比较**")
        rows = []
        for item in variants:
            if not isinstance(item, dict):
                continue
            recalls = item.get("focus_recall", {})
            if not isinstance(recalls, dict):
                recalls = {}
            rows.append(
                {
                    "变体": item.get("variant"),
                    "验证 Accuracy": item.get("accuracy"),
                    "验证 Macro-F1": item.get("macro_f1"),
                    "Happy Recall": recalls.get("happy"),
                    "Disgust Recall": recalls.get("disgust"),
                    "Surprise Recall": recalls.get("surprise"),
                    "关键点与对齐域": item.get("domain"),
                }
            )
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "验证 Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "验证 Macro-F1": st.column_config.NumberColumn(format="%.4f"),
                "Happy Recall": st.column_config.NumberColumn(format="%.4f"),
                "Disgust Recall": st.column_config.NumberColumn(format="%.4f"),
                "Surprise Recall": st.column_config.NumberColumn(format="%.4f"),
            },
        )

    selected = payload.get("selected_test")
    if isinstance(selected, dict):
        st.markdown("**部署模型最终测试**")
        metric_columns = st.columns(3)
        with metric_columns[0]:
            metric_card(
                "测试 Accuracy",
                format_number(selected.get("accuracy")),
                "只按验证集选择后评估一次",
            )
        with metric_columns[1]:
            metric_card(
                "测试 Macro-F1",
                format_number(selected.get("macro_f1")),
                "七类宏平均",
            )
        with metric_columns[2]:
            focus = selected.get("focus_recall", {})
            metric_card(
                "重点类别 Recall",
                (
                    f"H {format_number(focus.get('happy'))} · "
                    f"D {format_number(focus.get('disgust'))} · "
                    f"S {format_number(focus.get('surprise'))}"
                ),
                "Happy / Disgust / Surprise",
            )

        labels = selected.get("labels")
        confusion = selected.get("confusion_matrix")
        if confusion is not None:
            st.markdown("**最终测试混淆矩阵**")
            matrix = pd.DataFrame(confusion)
            if (
                isinstance(labels, list)
                and len(labels) == len(matrix)
                and len(labels) == len(matrix.columns)
            ):
                matrix.index = labels
                matrix.columns = labels
            st.dataframe(matrix, width="stretch")
    else:
        st.warning(str(selected))

    with st.expander("查看完整实验协议与原始结果"):
        st.json(payload)
    return True


def _render_mapping(payload: Dict[str, Any]) -> None:
    if _render_intensity_summary(payload):
        with st.expander("查看完整原始结果"):
            st.json(payload)
        return
    if _render_domain_alignment_experiment(payload):
        return

    rendered = _show_metric_group(
        "分类指标",
        payload,
        (
            ("Accuracy", ("accuracy", "acc", "classification_accuracy"), "按受试者划分后测试"),
            ("Macro-F1", ("macro_f1", "macro_f1_score"), "七类整体均衡指标"),
            ("Weighted-F1", ("weighted_f1", "weighted_f1_score"), "按类别频率加权"),
            ("样本数", ("n_samples", "sample_count", "test_samples"), "测试样本总数"),
        ),
    )
    rendered = (
        _show_metric_group(
            "强度弱监督指标",
            payload,
            (
                ("Spearman", ("spearman", "spearman_rho"), "代理目标，不是强度真值"),
                (
                    "成对排序一致率",
                    (
                        "mean_pairwise_consistency",
                        "mean_pairwise_accuracy",
                        "pairwise_accuracy",
                        "pairwise_ranking_accuracy",
                        "pair_accuracy",
                    ),
                    "序列内相对强弱",
                ),
                ("序列单调性", ("monotonicity", "sequence_monotonicity"), "强度曲线顺序一致性"),
                (
                    "峰值位置误差",
                    ("peak_error", "peak_position_error", "peak_location_error"),
                    "越低越好，需写明单位",
                ),
            ),
        )
        or rendered
    )

    ablation = _find_first(
        payload,
        ("ablation", "ablation_table", "comparison", "variants"),
    )
    if ablation:
        st.markdown("**消融实验**")
        try:
            st.dataframe(pd.DataFrame(ablation), hide_index=True, width="stretch")
            rendered = True
        except Exception:
            pass

    confusion = _find_first(payload, ("confusion_matrix", "confusion"))
    if confusion is not None:
        st.markdown("**混淆矩阵**")
        try:
            matrix = pd.DataFrame(confusion)
            labels = _find_first(payload, ("labels", "class_names"))
            if (
                isinstance(labels, list)
                and len(labels) == len(matrix)
                and len(labels) == len(matrix.columns)
            ):
                matrix.index = labels
                matrix.columns = labels
            st.dataframe(matrix, width="stretch")
            rendered = True
        except Exception:
            st.code(str(confusion))

    report = _find_first(payload, ("classification_report",))
    if report and isinstance(report, dict):
        st.markdown("**分类报告**")
        rows = []
        for label, values in report.items():
            if not isinstance(values, dict):
                continue
            rows.append(
                {
                    "类别": label,
                    "Precision": values.get("precision"),
                    "Recall": values.get("recall"),
                    "F1": values.get("f1-score"),
                    "Support": values.get("support"),
                }
            )
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            rendered = True

    per_class = _find_first(payload, ("per_class", "per_class_recall", "recall"))
    if per_class and isinstance(per_class, dict) and not report:
        st.markdown("**各类别 Recall**")
        st.dataframe(
            pd.DataFrame(
                [{"类别": key, "Recall": value} for key, value in per_class.items()]
            ),
            hide_index=True,
            width="stretch",
        )
        rendered = True

    if not rendered:
        missing_box(
            "该 JSON 未包含页面可识别的分类、强度或消融字段。"
            "下方保留完整原始内容，方便核对。"
        )
    with st.expander("查看完整原始结果", expanded=not rendered):
        st.json(payload)


def _render_result_file(path: Path) -> None:
    try:
        payload = read_result_file(path)
    except Exception as exc:
        st.error(f"结果文件读取失败：{exc}")
        return

    st.caption(
        f"来源：{path.relative_to(RESULTS_DIR.parent.parent)} · "
        f"{path.stat().st_size / 1024:.1f} KB"
    )
    if isinstance(payload, pd.DataFrame):
        st.dataframe(payload, hide_index=True, width="stretch")
    elif isinstance(payload, dict):
        _render_mapping(payload)
    else:
        st.code(str(payload), language="markdown" if path.suffix == ".md" else None)

    st.download_button(
        "下载原始结果文件",
        path.read_bytes(),
        file_name=path.name,
        mime="application/octet-stream",
        width="stretch",
    )


def render() -> None:
    section_title("CK+ 数据与实验评价", "只展示实验脚本实际生成的结果")
    info_note(
        "分类采用按受试者划分，避免同一人同时进入训练与测试。"
        "CK+ 不提供直接表情强度真值，强度指标必须表述为序列弱监督代理评价。"
    )

    intensity_overview = _load_intensity_overview()
    if intensity_overview is not None:
        section_title(
            "良好要求：CK+测试集强度估计性能",
            "直接展示已生成的强度评价结果，不修改或补写实验数字",
        )
        _render_intensity_summary(intensity_overview)
        st.write("")

    data_column, result_column = st.columns([1, 1.4])
    with data_column:
        st.markdown("**CK+ 原始数据状态**")
        archive = find_ckplus_zip()
        if archive is None:
            st.error("未找到 extended-cohn-kanade-images.zip。")
        else:
            st.success(f"已找到 {archive.name}（{archive.stat().st_size / 1024**3:.2f} GB）")
            st.caption("原始数据仅用于读取，不纳入源码提交包。")
            if st.button("检查目录与序列数量", width="stretch"):
                with st.spinner("正在读取压缩包目录…"):
                    subjects, catalog = get_ckplus_catalog()
                sequence_count = sum(len(items) for items in catalog.values())
                frame_count = sum(
                    len(frames)
                    for sequences in catalog.values()
                    for frames in sequences.values()
                )
                st.metric("受试者", len(subjects))
                st.metric("序列", sequence_count)
                st.metric("图像帧", frame_count)

    with result_column:
        st.markdown("**结果目录**")
        st.code(str(RESULTS_DIR), language=None)
        st.caption(
            "建议文件：classifier_metrics.json、intensity_metrics.json、"
            "ablation.csv、confusion_matrix.json。页面也接受其他 JSON / CSV / MD 结果。"
        )

    section_title("实验文件浏览器")
    files = scan_result_files()
    if not files:
        missing_box(
            "experiments/results/ 目前没有 JSON、CSV 或 Markdown 结果。"
            "这里不会填入示例指标。实验脚本生成结果后，刷新页面即可查看。"
        )
        st.markdown(
            "仍需补齐：分类 Accuracy / Macro-F1 / 各召回率、混淆矩阵、"
            "强度弱监督指标、固定阈值到可靠性门控的消融表。"
        )
        return

    labels = [
        f"{path.relative_to(RESULTS_DIR)}  ·  {path.stat().st_size / 1024:.1f} KB"
        for path in files
    ]
    choice = st.selectbox("选择结果文件", labels, key="evaluation_file")
    selected = files[labels.index(choice)]
    _render_result_file(selected)
