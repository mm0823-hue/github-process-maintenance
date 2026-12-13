"""Method boundaries, failure modes, and privacy notes."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from web.components import info_note, section_title
from web.core_adapter import get_core_status


def render() -> None:
    section_title("方法说明", "课程传统处理与外部辅助模块边界")
    info_note(
        "主流程使用灰度统计、几何归一化、HOG 特征与传统 SVM 分类，"
        "并在此基础上完成强度映射、个人基线统计、时序事件和可靠性门控。"
        "运行时不使用大模型 API 或在线图像编辑服务。"
    )

    columns = st.columns(3)
    boundaries = (
        (
            "外部辅助",
            "dlib / OpenCV 检测器",
            "负责人脸框、关键点或基础图像读取。页面与报告中均明确标注。",
        ),
        (
            "本项目核心",
            "质量检测 · 对齐 · 特征融合 · 时序",
            "HOG + SVM、强度代理、个人基线、事件检测、可靠性判断与网页。",
        ),
        (
            "解释边界",
            "可见表达变化",
            "只描述可观察线索与判断可靠性，不推断真实情绪或其他心理状态。",
        ),
    )
    for column, (label, title, body) in zip(columns, boundaries):
        with column:
            st.markdown(f"**{label}**")
            st.markdown(f"### {title}")
            st.caption(body)

    section_title("课程知识对应")
    course_rows = [
        ("灰度化与颜色空间", "亮度统计、质量检查、HOG 输入"),
        ("直方图与灰度统计", "曝光比例、熵、清晰度和质量分级"),
        ("邻域平滑", "对一维强度曲线做滑动窗口平均"),
        ("几何变换与插值", "眼部基准旋转缩放、统一人脸尺寸"),
        ("梯度", "HOG 方向梯度直方图"),
        ("传统分类器", "SVM 七类概率输出与置信度门控"),
        ("时序后处理", "固定阈值、曲线平滑、个人稳健基线与可靠性门控"),
    ]
    st.dataframe(
        pd.DataFrame(course_rows, columns=["课程知识", "在系统中的作用"]),
        hide_index=True,
        width="stretch",
    )

    section_title("失败案例检查表", "演示时应主动展示失败与降级")
    failures = [
        (
            "暗光 / 欠曝",
            "亮度过低、Laplacian 方差下降",
            "降低可靠性；提示补光；不输出强类别结论",
        ),
        (
            "逆光 / 过曝",
            "过曝比例高、面部纹理丢失",
            "启用增强试验；质量不足时拒绝解释",
        ),
        (
            "侧脸 / 低头",
            "关键点偏出、滚转或偏航较大",
            "标注姿态风险；对齐失败则返回不可靠",
        ),
        (
            "手部 / 眼镜遮挡",
            "嘴部或眼部关键点缺失、几何特征异常",
            "保留可见证据；排除受影响强度分量",
        ),
        (
            "远景 / 多人",
            "人脸占比小、检测框不稳定",
            "说明单脸适用边界；不做多人跟踪",
        ),
        (
            "实验室外表情差异",
            "CK+ 摆拍数据与生活场景分布不同",
            "用个人基线缓解主体差异；报告泛化局限",
        ),
        (
            "开心与惊讶 / 厌恶混淆",
            "露牙微笑与张口纹理相似；首选类别错误或置信度低于 0.40",
            "同时显示首选类别与不确定状态；记为失败案例，不手工改预测",
        ),
    ]
    st.dataframe(
        pd.DataFrame(failures, columns=["场景", "可观察证据", "页面处理原则"]),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "上表是验收场景，不是实验成功记录。只有 experiments/results/ 中存在"
        "对应结果时，评价页才会显示实际指标或案例。"
    )

    section_title("针对类别混淆的改进方向")
    st.markdown(
        """
1. 让 CK+ 训练和网页推理使用同一套 dlib 关键点与对齐流程，减少域差异。
2. 增加嘴角、嘴宽、张口程度和眼部开合等传统几何特征，重点区分开心、惊讶与厌恶。
3. 只在验证受试者上选择 HOG/SVM 参数，测试集最终只评估一次，并保留旧基线。
4. 将真实场景误判记录为失败案例，不通过硬编码、替换标签或删除不利数据抬分。
        """
    )

    section_title("传统方法的局限")
    st.markdown(
        """
1. CK+ 缺少直接强度真值，序列位置构造的标签只能评价代理目标。
2. HOG 对姿态、遮挡与光照变化敏感，实验室数据上的准确率不能直接代表真实场景。
3. 人脸检测和关键点依赖外部模型，其误差会传递到对齐与强度结果。
4. 单帧分类具有抖动，必须通过时间平滑、个人基线和可靠性门控处理；这些后处理也可能延迟提示。
5. 可见表情与表达风格不等于真实心理状态，系统应把“证据 + 可靠性”放在“结论”之前。
        """
    )

    section_title(
        "原始真实素材现场验收",
        "入口：图片分析 → 原图上传；演讲训练 → 连续摄像头练习",
    )
    st.warning(
        "CK+ 图片、网页截图裁剪、虚拟摄像头和测试视频都不能冒充原始真实素材。"
        "勾选只记录人工确认，页面无法自动证明照片来源或摄像头是否为物理设备。"
    )
    acceptance_items = (
        (
            "original_photo",
            "已使用手机或相机拍摄的原始照片，而非 CK+、截图裁剪或网络图片",
        ),
        (
            "photo_analysis",
            "已在“图片分析”中上传该原图并生成最终人脸标注图",
        ),
        (
            "physical_camera",
            "已允许浏览器访问当前电脑的物理摄像头并完成连续视频录制",
        ),
        (
            "device_confirmed",
            "已人工确认摄像头画面来自物理设备，而非虚拟摄像头",
        ),
        (
            "camera_analysis",
            "已分析连续摄像头视频并检查个人基线、强度时间轴和判断可靠性",
        ),
        (
            "failure_recorded",
            "已记录文件名或拍摄时间，以及权限、检测、对齐或分类失败现象",
        ),
    )
    with st.container(border=True):
        checked = []
        for key, label in acceptance_items:
            checked.append(
                st.checkbox(
                    label,
                    key=f"acceptance_{key}",
                )
            )
        ready = all(checked)
        if ready:
            st.success("现场验收清单已全部人工确认。")
        else:
            st.info(
                f"当前确认 {sum(checked)}/{len(checked)} 项，"
                "未完成项不能写成真实素材验收通过。"
            )
        checklist = {
            "scope": "原始真实照片与物理本地摄像头",
            "manual_confirmation_only": True,
            "items": [
                {"item": label, "confirmed": value}
                for (_, label), value in zip(acceptance_items, checked)
            ],
            "all_confirmed": ready,
        }
        st.download_button(
            "下载现场验收清单",
            json.dumps(checklist, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="speech_mirror_acceptance_checklist.json",
            mime="application/json",
            width="content",
        )

    section_title("隐私与运行方式")
    st.markdown(
        """
- 图片、视频和摄像头画面只在本地 Python 进程内处理，不调用在线图像接口。
- 上传视频分析会写入一个临时文件供 OpenCV 读取，处理结束或异常后自动删除。
- 页面默认只保存当前会话的最新结果；刷新或关闭会话后不依赖云端保存。
- 导出前请确认图像中是否包含不愿公开的人脸信息。
        """
    )

    status = get_core_status()
    section_title("当前接口状态")
    if status.available:
        st.success(f"{status.module_name} · {status.detail}")
        if status.service_info:
            st.json(status.service_info)
    else:
        st.warning(f"{status.module_name} · {status.detail}")
        st.code(
            "src.app_service\n"
            "  service_info()\n"
            "  analyze_image(image_rgb, context=None, progress_callback=None)\n"
            "  analyze_video(video_path, progress_callback=None, sample_fps=2.0)",
            language="text",
        )
