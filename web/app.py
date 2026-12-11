"""Top-level Streamlit composition."""

from __future__ import annotations

import platform

import streamlit as st

from web.components import page_header, section_title
from web.core_adapter import get_core_status
from web.pages import evaluation_page, image_page, methods_page, speech_page
from web.style import inject_css


def _sidebar() -> None:
    with st.sidebar:
        st.markdown("## 演讲之镜")
        st.caption("可见表达变化的本地分析工具")
        st.divider()

        status = get_core_status()
        st.markdown("**算法接口**")
        if status.available:
            st.success("已接通")
            st.caption(status.module_name)
        else:
            st.warning("尚未接通")
            st.caption(status.module_name)
            st.caption(status.detail)

        st.markdown("**现场演示顺序**")
        st.markdown(
            "1. CK+ 选一帧，展示基础输出\n"
            "2. 上传真实图片\n"
            "3. 上传视频，展示基线与时序\n"
            "4. 摄像头拍照\n"
            "5. 打开 CK+ 评价与失败案例"
        )

        st.divider()
        st.markdown("**解释边界**")
        st.caption(
            "系统描述可见表达变化、紧张表现线索与判断可靠性，"
            "不推断真实情绪或心理状态。"
        )
        st.markdown("**运行环境**")
        st.code(
            "python -m streamlit run app.py",
            language="powershell",
        )
        st.caption(f"当前 Python {platform.python_version()} · 建议 3.10")


def main() -> None:
    st.set_page_config(
        page_title="演讲之镜 · 可见表达变化分析",
        page_icon="🪞",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    _sidebar()
    page_header()

    tabs = st.tabs(["图片分析", "演讲训练", "CK+ 评价", "方法与失败案例"])
    with tabs[0]:
        image_page.render()
    with tabs[1]:
        speech_page.render()
    with tabs[2]:
        evaluation_page.render()
    with tabs[3]:
        methods_page.render()

    st.divider()
    st.caption(
        "演讲之镜 · 数字图像处理课程项目 · "
        "传统图像处理与传统分类器为主 · 图片与视频在本地处理"
    )
