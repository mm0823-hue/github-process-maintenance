"""Capture reproducible code, web, and AI-dialogue evidence for the report."""

from __future__ import annotations

import argparse
import html
import sys
import tempfile
import time
from pathlib import Path
from typing import Iterable, Sequence

import cv2
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ckplus import load_ckplus_catalog, read_ckplus_image


ASSET_DIR = ROOT / "docs" / "report-assets"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
APP_URL = "http://127.0.0.1:8501"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        Path(r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _code_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = (
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\CascadiaMono.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
    )
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def _read_lines(path: Path, start: int, end: int) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines[start - 1 : end]


def _code_panel(
    label: str,
    source: Path,
    start: int,
    end: int,
    width: int = 1800,
) -> Image.Image:
    code_lines = _read_lines(source, start, end)
    code_font = _code_font(22)
    title_font = _font(25, bold=True)
    meta_font = _font(19)
    line_height = 31
    header_height = 96
    padding = 36
    height = header_height + padding + line_height * len(code_lines) + 30
    image = Image.new("RGB", (width, height), "#0F172A")
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, header_height], fill="#1E293B")
    draw.rectangle([0, header_height - 5, width, header_height], fill="#4D7EA8")
    draw.text((32, 20), label, font=title_font, fill="#F8FAFC")
    relative = source.relative_to(ROOT).as_posix()
    draw.text(
        (32, 56),
        f"{relative}  ·  第 {start}-{end} 行",
        font=meta_font,
        fill="#AFC3D9",
    )
    for index, line in enumerate(code_lines, start=start):
        y = header_height + 22 + (index - start) * line_height
        draw.text((30, y), f"{index:>3}", font=code_font, fill="#64748B")
        draw.text((104, y), line.expandtabs(4), font=code_font, fill="#E2E8F0")
    return image


def create_code_snapshots() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    snapshots = {
        "code_quality.png": [
            (
                "灰度直方图、曝光比例与 Laplacian 清晰度",
                ROOT / "src" / "quality.py",
                10,
                24,
            )
        ],
        "code_face_align.png": [
            (
                "dlib 人脸框与 68 点检测",
                ROOT / "src" / "face_pipeline.py",
                117,
                139,
            ),
            (
                "双眼相似变换与双线性插值",
                ROOT / "src" / "preprocess.py",
                45,
                77,
            ),
        ],
        "code_features.png": [
            (
                "HOG、LBP 与几何特征入口",
                ROOT / "src" / "features.py",
                62,
                118,
            ),
            (
                "增强的嘴、眼与面部几何比例特征",
                ROOT / "src" / "features.py",
                180,
                228,
            ),
        ],
        "code_classifier.png": [
            (
                "特征契约、SVM 推理、首选类别与不确定状态",
                ROOT / "src" / "classifier.py",
                156,
                221,
            )
        ],
        "code_intensity.png": [
            (
                "CK+ 序列位置弱标签与随机森林特征",
                ROOT / "train" / "train_intensity.py",
                49,
                79,
            ),
            (
                "随机森林预测与三路强度融合",
                ROOT / "src" / "intensity.py",
                41,
                70,
            ),
        ],
        "code_temporal_reliability.png": [
            (
                "个人稳健基线与低表达阈值",
                ROOT / "src" / "temporal.py",
                11,
                43,
            ),
            (
                "图像质量、关键点、置信度与侧转的可靠性门控",
                ROOT / "src" / "reliability.py",
                8,
                39,
            ),
        ],
    }
    for filename, panels in snapshots.items():
        rendered = [
            _code_panel(label, source, start, end)
            for label, source, start, end in panels
        ]
        spacer = 28
        width = max(item.width for item in rendered)
        height = sum(item.height for item in rendered) + spacer * (len(rendered) - 1)
        canvas = Image.new("RGB", (width, height), "#E9EEF5")
        y = 0
        for item in rendered:
            canvas.paste(item, (0, y))
            y += item.height + spacer
        canvas.save(ASSET_DIR / filename)
        print(f"code screenshot: {filename}")


def _make_sample_video(path: Path) -> None:
    catalog = load_ckplus_catalog()
    sequence = next(
        item
        for item in catalog.expressed_sequences()
        if item.key == ("S005", "001")
    )
    writer = None
    try:
        frame_index = 0
        for repeat in range(3):
            for index in range(sequence.frame_count):
                rgb = read_ckplus_image(sequence, index)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                if writer is None:
                    height, width = bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        2.0,
                        (width, height),
                    )
                writer.write(bgr)
                frame_index += 1
                if frame_index >= 18:
                    return
    finally:
        if writer is not None:
            writer.release()


def _wait_for_text(page: Page, text: str, timeout: int = 180_000) -> None:
    page.get_by_text(text, exact=False).first.wait_for(
        state="visible",
        timeout=timeout,
    )


def _scroll_and_shot(page: Page, text: str, output: Path) -> None:
    locator = page.get_by_text(text, exact=False).first
    locator.scroll_into_view_if_needed()
    page.wait_for_timeout(900)
    output.parent.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(output), full_page=False)
    print(f"web screenshot: {output.name}")


def create_web_screenshots(app_url: str) -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if not CHROME.is_file():
        raise FileNotFoundError(f"Chrome executable not found: {CHROME}")
    with tempfile.TemporaryDirectory(prefix="speech-mirror-web-") as temp:
        video_path = Path(temp) / "ckplus_report_demo.mp4"
        _make_sample_video(video_path)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(CHROME),
                headless=True,
            )
            page = browser.new_page(
                viewport={"width": 1440, "height": 1200},
                device_scale_factor=1.25,
            )
            page.goto(app_url, wait_until="domcontentloaded", timeout=120_000)
            _wait_for_text(page, "演讲之镜")

            page.get_by_role("tab", name="图片分析").click()
            page.get_by_role("button", name="加载这张 CK+ 示例").click()
            _wait_for_text(page, "CK+ 示例已载入")
            page.get_by_role("button", name="运行图片分析").click()
            _wait_for_text(page, "完整输出")
            _scroll_and_shot(
                page,
                "完整输出",
                ASSET_DIR / "web_image_result.png",
            )

            page.get_by_role("tab", name="演讲训练").click()
            file_input = page.locator('input[type="file"]').last
            file_input.set_input_files(str(video_path))
            page.get_by_role("button", name="运行视频分析").wait_for(
                state="visible",
                timeout=60_000,
            )
            page.get_by_role("button", name="运行视频分析").click()
            _wait_for_text(page, "训练摘要")
            _scroll_and_shot(
                page,
                "可见表达强度曲线",
                ASSET_DIR / "web_speech_result.png",
            )

            page.get_by_role("tab", name="CK+ 评价").click()
            _wait_for_text(page, "实验文件浏览器")
            _scroll_and_shot(
                page,
                "分类指标",
                ASSET_DIR / "web_evaluation_result.png",
            )

            page.get_by_role("tab", name="方法与失败案例").click()
            _wait_for_text(page, "课程知识对应")
            _scroll_and_shot(
                page,
                "方法说明",
                ASSET_DIR / "web_methods_result.png",
            )
            browser.close()


AI_DIALOGUE = [
    (
        "user",
        "报告负责人任务：完整阅读老师要求、课程底座和实验结果；"
        "不得把第三方模型包装成原创，不得编造实验数字。",
    ),
    (
        "ai",
        "先核对老师要求、选题边界和项目证据，再建立可追溯的报告结构。"
        "没有运行的指标不填写，外部模型和本人工作分表说明。",
    ),
    (
        "user",
        "我有点看不懂，大白话说可以吗？为什么是 68 个关键点，"
        "置信度是什么，CK+ 强度评价又是什么意思？",
    ),
    (
        "ai",
        "68 点是 dlib 模型和 CK+ 标注采用的固定布局；置信度是七类概率中的最高项，"
        "不是正确率；CK+ 没有逐帧强度真值，因此用序列位置弱标签评价曲线排序。",
    ),
    (
        "user",
        "dlib 是什么，是老师给的吗？",
    ),
    (
        "ai",
        "dlib 是本机运行的开源第三方工具包，不是老师提供的。"
        "项目只把它用于人脸框和关键点，表情分类、强度、时序和可靠性由本项目实现。",
    ),
]


def create_ai_dialogue_figure() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    messages = []
    for role, text in AI_DIALOGUE:
        role_name = "我" if role == "user" else "AI"
        role_class = "user" if role == "user" else "ai"
        messages.append(
            f"""
            <article class="message {role_class}">
              <div class="role">{role_name}</div>
              <div class="bubble">{html.escape(text)}</div>
            </article>
            """
        )
    document = f"""
    <!doctype html>
    <html lang="zh-CN">
    <head>
      <meta charset="utf-8">
      <style>
        * {{ box-sizing: border-box; }}
        body {{
          margin: 0;
          background: #edf2f7;
          color: #172033;
          font-family: "Microsoft YaHei", "PingFang SC", sans-serif;
        }}
        .frame {{
          width: 1380px;
          min-height: 1080px;
          margin: 0 auto;
          padding: 54px 76px 64px;
          background: #f8fafc;
        }}
        h1 {{
          margin: 0 0 12px;
          font-size: 40px;
          font-weight: 700;
          letter-spacing: 1px;
        }}
        .subtitle {{
          color: #526173;
          font-size: 21px;
          margin-bottom: 34px;
        }}
        .message {{
          display: grid;
          grid-template-columns: 70px 1fr;
          gap: 20px;
          margin: 23px 0;
          align-items: start;
        }}
        .role {{
          padding-top: 17px;
          font-weight: 700;
          color: #334155;
          text-align: center;
          font-size: 21px;
        }}
        .bubble {{
          border: 1px solid #cfd9e5;
          border-radius: 18px;
          padding: 22px 28px;
          font-size: 24px;
          line-height: 1.65;
          box-shadow: 0 4px 14px rgba(36, 63, 96, 0.06);
        }}
        .user .bubble {{
          background: #e8f1fb;
          border-color: #b8cfe5;
        }}
        .ai .bubble {{
          background: #ffffff;
        }}
        .note {{
          margin-top: 34px;
          padding-top: 20px;
          border-top: 1px solid #cbd5e1;
          color: #5b6777;
          font-size: 18px;
        }}
      </style>
    </head>
    <body>
      <main class="frame">
        <h1>与 AI 的项目协作交流摘录</h1>
        <div class="subtitle">据“演讲之镜：实验报告”对话及当前项目审核对话整理</div>
        {''.join(messages)}
        <div class="note">交流原则：AI 负责检索、整理、代码检查和文字草拟；实验事实、引用边界与最终提交内容由我复核。</div>
      </main>
    </body>
    </html>
    """
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(CHROME),
            headless=True,
        )
        page = browser.new_page(
            viewport={"width": 1380, "height": 1080},
            device_scale_factor=1.25,
        )
        page.set_content(document, wait_until="load")
        page.screenshot(
            path=str(ASSET_DIR / "ai_interaction.png"),
            full_page=True,
        )
        browser.close()
    print("ai screenshot: ai_interaction.png")


def create_all() -> None:
    create_code_snapshots()
    create_ai_dialogue_figure()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--web",
        action="store_true",
        help="Also capture screenshots from the running Streamlit application.",
    )
    parser.add_argument(
        "--url",
        default=APP_URL,
        help="Streamlit application URL used by --web.",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    create_all()
    if args.web:
        create_web_screenshots(args.url)
    print(f"Evidence capture finished in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
