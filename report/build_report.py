"""Build the Speech Mirror course report from its Markdown source.

Run with the bundled Python runtime:
    python report/build_report.py
"""

from __future__ import annotations

import collections
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
ASSET_DIR = ROOT / "docs" / "report-assets"
SOURCE_MD = REPORT_DIR / "实验报告_初稿.md"
OUTPUT_DOCX = REPORT_DIR / "实验报告_修订版.docx"
EMOTION_ZIP = ROOT / "CK+" / "data" / "Emotion_labels.zip"
FIRST_IMAGE_DIR = ROOT / "experiments" / "results" / "first_ckplus_image"
CLASSIFIER_METRICS = (
    ROOT
    / "experiments"
    / "results"
    / "baseline_classifier_20261212"
    / "current_model_metrics.json"
)
DOMAIN_ALIGNED_METRICS = (
    ROOT
    / "experiments"
    / "results"
    / "domain_aligned_classifier"
    / "domain_alignment_experiment.json"
)
INTENSITY_SEQUENCE_CSV = (
    ROOT / "experiments" / "results" / "intensity" / "sequence_metrics.csv"
)
TEMPORAL_ABLATION_JSON = (
    ROOT
    / "experiments"
    / "results"
    / "temporal_ablation"
    / "temporal_ablation.json"
)

BLACK = "000000"
NAVY = "243F60"
PALE_BLUE = "EAF1F8"
MID_BLUE = "D7E3F0"
BORDER = "D9D9D9"
BODY_FONT = "SimSun"
HEADING_FONT = "Microsoft YaHei"


def _set_run_font(run, name: str, size: float | None = None, bold: bool | None = None):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def _clear_cell(cell):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    return paragraph


def _set_cell_shading(cell, fill: str):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def _set_cell_width(cell, width_inches: float):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def _set_cell_margins(cell, top=90, start=90, bottom=90, end=90):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "5")
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), BORDER)


def _set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)


def _add_page_field(paragraph):
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])
    _set_run_font(run, BODY_FONT, 9)


def _configure_document(document: Document):
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.78)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.82)
    section.right_margin = Inches(0.82)
    section.header_distance = Inches(0.28)
    section.footer_distance = Inches(0.28)

    normal = document.styles["Normal"]
    normal.font.name = BODY_FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.first_line_indent = Pt(22)

    for style_name, size, before, after in (
        ("Title", 23, 0, 12),
        ("Heading 1", 16, 18, 8),
        ("Heading 2", 13, 13, 5),
        ("Heading 3", 11.5, 10, 4),
    ):
        style = document.styles[style_name]
        style.font.name = HEADING_FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), HEADING_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.keep_together = True
        style.paragraph_format.first_line_indent = Pt(0)

    title_style = document.styles["Title"]
    title_style_p_pr = title_style._element.get_or_add_pPr()
    for border in list(title_style_p_pr.findall(qn("w:pBdr"))):
        title_style_p_pr.remove(border)

    for style_name in ("List Bullet", "List Number"):
        style = document.styles[style_name]
        style.font.name = BODY_FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
        style.font.size = Pt(11)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.first_line_indent = Pt(0)

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prefix = paragraph.add_run("第 ")
    _set_run_font(prefix, BODY_FONT, 9)
    _add_page_field(paragraph)
    suffix = paragraph.add_run(" 页")
    _set_run_font(suffix, BODY_FONT, 9)

    props = document.core_properties
    props.title = "演讲之镜实验报告修订版"
    props.subject = "数字图像处理期末大作业选题一"
    props.author = "待填写"
    props.keywords = "数字图像处理, CK+, HOG, SVM, 弱监督, 演讲表达"


def _font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def _rounded_box(draw, box, text, fill, outline="#4F5F70", font_size=32):
    draw.rounded_rectangle(box, radius=18, fill=fill, outline=outline, width=3)
    x1, y1, x2, y2 = box
    draw.multiline_text(
        ((x1 + x2) / 2, (y1 + y2) / 2),
        text,
        font=_font(font_size),
        fill="#111111",
        anchor="mm",
        align="center",
        spacing=7,
    )


def _arrow(draw, start, end, color="#44515E", width=4):
    draw.line([start, end], fill=color, width=width)
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1
    length = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (x2, y2)
    base = (x2 - ux * 20, y2 - uy * 20)
    draw.polygon(
        [
            tip,
            (base[0] + px * 9, base[1] + py * 9),
            (base[0] - px * 9, base[1] - py * 9),
        ],
        fill=color,
    )


def _generate_flowchart(path: Path):
    image = Image.new("RGB", (2100, 1450), "white")
    draw = ImageDraw.Draw(image)

    central = [
        ("图片 / 视频 / 摄像头", (600, 102, 1500, 210), "#E8EEF5"),
        ("输入预览与质量检测", (600, 292, 1500, 400), "#F4F6F8"),
        ("dlib 人脸框与 68 点关键点", (535, 482, 1565, 590), "#F4F6F8"),
        ("双眼对齐与双线性插值", (600, 672, 1500, 780), "#F4F6F8"),
    ]
    for text, box, fill in central:
        _rounded_box(draw, box, text, fill, font_size=34)

    branch = [
        ("HOG / LBP 外观特征", (245, 860, 945, 988), "#DCE7F3"),
        ("眼、嘴几何比例", (1155, 860, 1855, 988), "#E6EDF4"),
    ]
    for text, box, fill in branch:
        _rounded_box(draw, box, text, fill, font_size=31)

    right = [
        ("SVM 分类\n与弱监督强度", (1480, 1058, 1838, 1192), "#D9E5F1"),
        ("个人基线\n与时序事件", (1480, 1212, 1838, 1346), "#D9E5F1"),
        ("可靠性门控\n与演讲报告", (1480, 1366, 1838, 1420), "#D9E5F1"),
    ]
    # Avoid overly tight bottom placement.
    right = [
        ("SVM 分类\n与弱监督强度", (1480, 1040, 1838, 1164), "#D9E5F1"),
        ("个人基线\n与时序事件", (1480, 1190, 1838, 1316), "#D9E5F1"),
        ("可靠性门控\n与演讲报告", (1480, 1342, 1838, 1418), "#D9E5F1"),
    ]
    for text, box, fill in right:
        _rounded_box(draw, box, text, fill, font_size=29)

    _arrow(draw, (1050, 210), (1050, 292))
    _arrow(draw, (1050, 400), (1050, 482))
    _arrow(draw, (1050, 590), (1050, 672))
    _arrow(draw, (1050, 780), (595, 860))
    _arrow(draw, (1050, 780), (1505, 860))
    _arrow(draw, (945, 924), (1480, 1088))
    _arrow(draw, (1855, 924), (1659, 1040))
    _arrow(draw, (1659, 1164), (1659, 1190))
    _arrow(draw, (1659, 1316), (1659, 1342))

    draw.text(
        (70, 1338),
        "外部模块：dlib 检测与关键点",
        font=_font(26),
        fill="#555555",
    )
    draw.text(
        (70, 1382),
        "本项目：质量、对齐、特征融合、强度、时序、门控与报告",
        font=_font(26),
        fill="#555555",
    )
    image.save(path, dpi=(300, 300))


def _count_ckplus_emotions() -> collections.Counter[int]:
    counts: collections.Counter[int] = collections.Counter()
    with zipfile.ZipFile(EMOTION_ZIP) as archive:
        for name in archive.namelist():
            if not name.endswith("_emotion.txt"):
                continue
            raw = archive.read(name).decode("utf-8-sig", "replace").strip()
            if raw:
                counts[int(float(raw))] += 1
    return counts


def _generate_ckplus_chart(path: Path):
    labels = ["愤怒", "蔑视", "厌恶", "恐惧", "快乐", "悲伤", "惊讶"]
    counts = _count_ckplus_emotions()
    values = [counts[index] for index in range(1, 8)]
    width, height = 2100, 760
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 170, 70, 38, 108
    plot_left, plot_right = left, width - right
    plot_top, plot_bottom = top, height - bottom
    y_max = 100

    for tick in range(0, 101, 20):
        y = plot_bottom - (tick / y_max) * (plot_bottom - plot_top)
        draw.line([(plot_left, y), (plot_right, y)], fill="#D9D9D9", width=2)
        draw.text(
            (plot_left - 24, y),
            str(tick),
            font=_font(24),
            fill="#444444",
            anchor="rm",
        )

    slot = (plot_right - plot_left) / len(labels)
    bar_width = slot * 0.56
    for index, (label, value) in enumerate(zip(labels, values)):
        center = plot_left + slot * (index + 0.5)
        bar_top = plot_bottom - (value / y_max) * (plot_bottom - plot_top)
        box = [
            center - bar_width / 2,
            bar_top,
            center + bar_width / 2,
            plot_bottom,
        ]
        draw.rounded_rectangle(box, radius=7, fill="#526D8D")
        draw.text(
            (center, bar_top - 16),
            str(value),
            font=_font(27, bold=True),
            fill="#111111",
            anchor="mb",
        )
        draw.text(
            (center, plot_bottom + 32),
            label,
            font=_font(28),
            fill="#111111",
            anchor="ma",
        )

    draw.line([(plot_left, plot_bottom), (plot_right, plot_bottom)], fill="#A6A6A6", width=3)
    draw.text(
        (32, (plot_top + plot_bottom) / 2),
        "CK+ 表情序列数",
        font=_font(27),
        fill="#222222",
        anchor="lm",
    )
    image.save(path, dpi=(300, 300))


def _generate_first_image_figure(path: Path):
    face = Image.open(FIRST_IMAGE_DIR / "01_face_box.png").convert("RGB")
    points = Image.open(FIRST_IMAGE_DIR / "02_landmarks.png").convert("RGB")
    aligned = Image.open(FIRST_IMAGE_DIR / "03_aligned_face.png").convert("RGB")

    canvas = Image.new("RGB", (1800, 740), "white")
    draw = ImageDraw.Draw(canvas)
    panels = [
        ("人脸框", face, 45, 105, 650, 498),
        ("68 点关键点", points, 745, 105, 650, 498),
        ("对齐人脸 160×160", aligned, 1450, 105, 305, 305),
    ]
    for label, source, x, y, width, height in panels:
        draw.text(
            (x, 47),
            label,
            font=_font(32, bold=True),
            fill="#111111",
            anchor="ma",
        )
        resized = source.copy()
        resized.thumbnail((width, height), Image.Resampling.LANCZOS)
        image_x = x + (width - resized.width) // 2
        image_y = y + (height - resized.height) // 2
        canvas.paste(resized, (image_x, image_y))
        draw.rectangle(
            [x, y, x + width, y + height],
            outline="#D0D7DE",
            width=2,
        )
    draw.text(
        (70, 665),
        "数据来源：CK+ S005/001 末帧；检测与关键点由 dlib 实际运行生成",
        font=_font(23),
        fill="#555555",
    )
    canvas.save(path, dpi=(300, 300))


def _generate_confusion_figure(path: Path):
    with CLASSIFIER_METRICS.open(encoding="utf-8") as handle:
        old_payload = json.load(handle)["test"]
    with DOMAIN_ALIGNED_METRICS.open(encoding="utf-8") as handle:
        new_payload = json.load(handle)["selected_test"]
    labels_en = ["anger", "contempt", "disgust", "fear", "happy", "sad", "surprise"]
    labels_zh = {
        "anger": "愤怒",
        "contempt": "蔑视",
        "disgust": "厌恶",
        "fear": "恐惧",
        "happy": "快乐",
        "sad": "悲伤",
        "surprise": "惊讶",
    }
    old_matrix = old_payload["confusion_matrix"]
    new_matrix = new_payload["confusion_matrix"]
    palette = ["#F5F8FB", "#DCE8F4", "#BDD3EA", "#94B7DC", "#648EBB", "#315B89"]
    maximum = max(
        max(max(row) for row in old_matrix),
        max(max(row) for row in new_matrix),
    )
    canvas = Image.new("RGB", (2600, 1570), "white")
    draw = ImageDraw.Draw(canvas)

    def draw_matrix(
        matrix,
        left: int,
        title: str,
        metric_text: str,
    ) -> None:
        top = 305
        cell = 130
        grid_right = left + cell * len(labels_en)
        grid_bottom = top + cell * len(labels_en)
        draw.text(
            (left + (grid_right - left) / 2, 105),
            title,
            font=_font(34, bold=True),
            fill="#111111",
            anchor="ma",
        )
        draw.text(
            (left + (grid_right - left) / 2, 160),
            metric_text,
            font=_font(25, bold=True),
            fill="#334155",
            anchor="ma",
        )
        draw.text(
            (left + (grid_right - left) / 2, 220),
            "预测类别",
            font=_font(25, bold=True),
            fill="#111111",
            anchor="ma",
        )
        draw.text(
            (left - 215, top + (grid_bottom - top) / 2),
            "真实类别",
            font=_font(25, bold=True),
            fill="#111111",
            anchor="lm",
        )
        for col, label in enumerate(labels_en):
            draw.text(
                (left + cell * (col + 0.5), 270),
                labels_zh[label],
                font=_font(22, bold=True),
                fill="#111111",
                anchor="ma",
            )
        for row, label in enumerate(labels_en):
            draw.text(
                (left - 22, top + cell * (row + 0.5)),
                labels_zh[label],
                font=_font(22, bold=True),
                fill="#111111",
                anchor="rm",
            )
        for row, values in enumerate(matrix):
            for col, value in enumerate(values):
                ratio = float(value) / max(1, maximum)
                color = palette[
                    min(len(palette) - 1, int(ratio * (len(palette) - 1)))
                ]
                x1 = left + col * cell
                y1 = top + row * cell
                draw.rectangle(
                    [x1, y1, x1 + cell, y1 + cell],
                    fill=color,
                    outline="#FFFFFF",
                    width=3,
                )
                draw.text(
                    (x1 + cell / 2, y1 + cell / 2),
                    str(value),
                    font=_font(28, bold=True),
                    fill="#FFFFFF" if value >= 6 else "#111111",
                    anchor="mm",
                )
        draw.rectangle(
            [left, top, grid_right, grid_bottom],
            outline="#5F6B76",
            width=3,
        )

    draw_matrix(
        old_matrix,
        340,
        "旧模型",
        "Accuracy 0.4000  ·  Macro-F1 0.2456",
    )
    draw_matrix(
        new_matrix,
        1540,
        "dlib 域一致改进模型",
        "Accuracy 0.9429  ·  Macro-F1 0.9189",
    )
    draw.text(
        (1300, 1280),
        "两组均为 35 个受试者隔离测试序列；颜色按两组共同最大值归一化",
        font=_font(25),
        fill="#111111",
        anchor="ma",
    )
    canvas.save(path, dpi=(300, 300))


def _generate_intensity_distribution(path: Path):
    with INTENSITY_SEQUENCE_CSV.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: float(row["spearman"]))
    values = [float(row["spearman"]) for row in rows]
    mean_value = sum(values) / len(values)
    median_value = 0.8823529411764706

    canvas = Image.new("RGB", (1900, 1080), "white")
    draw = ImageDraw.Draw(canvas)
    left, right, top, bottom = 190, 60, 170, 170
    plot_left, plot_right = left, 1840
    plot_top, plot_bottom = top, 910
    zero_y = (plot_top + plot_bottom) / 2

    def value_y(value: float) -> float:
        return plot_top + (1.0 - value) / 2.0 * (plot_bottom - plot_top)

    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        y = value_y(tick)
        draw.line([(plot_left, y), (plot_right, y)], fill="#D6DCE2", width=2)
        draw.text(
            (plot_left - 24, y),
            f"{tick:.1f}",
            font=_font(24),
            fill="#444444",
            anchor="rm",
        )

    slot = (plot_right - plot_left) / len(rows)
    bar_width = slot * 0.62
    for index, (row, value) in enumerate(zip(rows, values)):
        center = plot_left + slot * (index + 0.5)
        y = value_y(value)
        color = "#C95F5F" if value < 0 else "#4F7398"
        draw.rounded_rectangle(
            [center - bar_width / 2, min(y, zero_y), center + bar_width / 2, max(y, zero_y)],
            radius=4,
            fill=color,
        )

    for stat_value, label, color in (
        (mean_value, "Mean", "#234E70"),
        (median_value, "Median", "#8B6B35"),
    ):
        y = value_y(stat_value)
        for x in range(plot_left, plot_right, 26):
            draw.line([(x, y), (min(x + 13, plot_right), y)], fill=color, width=3)
        draw.text(
            (plot_right - 10, y - 12),
            f"{label} {stat_value:.5f}",
            font=_font(24, bold=True),
            fill=color,
            anchor="rb",
        )

    draw.line([(plot_left, zero_y), (plot_right, zero_y)], fill="#69747E", width=3)
    draw.text(
        (55, (plot_top + plot_bottom) / 2),
        "Spearman ρ",
        font=_font(28, bold=True),
        fill="#111111",
        anchor="lm",
    )
    worst = rows[:3]
    worst_text = "最低三条：" + "   ".join(
        f"{row['subject']}/{row['sequence']} {float(row['spearman']):.3f}"
        for row in worst
    )
    draw.text(
        (plot_left, 960),
        worst_text,
        font=_font(24),
        fill="#7A3030",
    )
    draw.text(
        (plot_left, 1005),
        "35 / 35 条序列的相关系数有限；柱按 Spearman 从低到高排序",
        font=_font(23),
        fill="#555555",
    )
    canvas.save(path, dpi=(300, 300))


def _generate_temporal_ablation_chart(path: Path):
    with TEMPORAL_ABLATION_JSON.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    order = [
        ("fixed_raw", "固定原始预测"),
        ("fixed_smoothed", "固定阈值\n+平滑"),
        ("personal_baseline", "个人基线"),
        ("baseline_reliability_gated", "个人基线\n+可靠性门控"),
    ]
    variants = payload["variants"]

    canvas = Image.new("RGB", (1900, 850), "white")
    draw = ImageDraw.Draw(canvas)
    left, right, top, bottom = 180, 80, 120, 110
    plot_left, plot_right = left, 1820
    plot_top, plot_bottom = top, 600

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = plot_bottom - tick * (plot_bottom - plot_top)
        draw.line([(plot_left, y), (plot_right, y)], fill="#D9DEE4", width=2)
        draw.text(
            (plot_left - 22, y),
            f"{tick:.1f}",
            font=_font(23),
            fill="#444444",
            anchor="rm",
        )

    slot = (plot_right - plot_left) / len(order)
    bar_width = slot * 0.23
    for index, (key, label) in enumerate(order):
        item = variants[key]
        center = plot_left + slot * (index + 0.5)
        for offset, value, color in (
            (-bar_width * 0.58, item["mean_spearman"], "#496E96"),
            (bar_width * 0.58, item["mean_low_state_f1"], "#C58A43"),
        ):
            x1 = center + offset - bar_width / 2
            x2 = center + offset + bar_width / 2
            y = plot_bottom - float(value) * (plot_bottom - plot_top)
            draw.rounded_rectangle(
                [x1, y, x2, plot_bottom],
                radius=5,
                fill=color,
            )
            draw.text(
                (center + offset, y - 12),
                f"{float(value):.3f}",
                font=_font(22, bold=True),
                fill="#111111",
                anchor="mb",
            )
        draw.multiline_text(
            (center, plot_bottom + 24),
            label,
            font=_font(24),
            fill="#111111",
            anchor="ma",
            align="center",
            spacing=5,
        )
        draw.text(
            (center, plot_bottom + 98),
            f"有限 n={item['finite_spearman_count']}",
            font=_font(21),
            fill="#555555",
            anchor="ma",
        )

    draw.rectangle([1330, 48, 1360, 78], fill="#496E96")
    draw.text((1375, 63), "Mean Spearman", font=_font(24), fill="#111111", anchor="lm")
    draw.rectangle([1610, 48, 1640, 78], fill="#C58A43")
    draw.text((1655, 63), "低状态 F1 代理", font=_font(24), fill="#111111", anchor="lm")
    draw.text(
        (left, 805),
        "低状态 F1 是 CK+ 帧级弱标签代理，不是真实演讲事件 F1",
        font=_font(23),
        fill="#555555",
    )
    canvas.save(path, dpi=(300, 300))


def _ensure_assets():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    flow = ASSET_DIR / "system_flow.png"
    counts = ASSET_DIR / "ckplus_emotion_counts.png"
    first_image = ASSET_DIR / "first_ckplus_pipeline.png"
    confusion = ASSET_DIR / "classifier_confusion_matrix.png"
    intensity = ASSET_DIR / "intensity_spearman_distribution.png"
    temporal = ASSET_DIR / "temporal_ablation.png"
    code_quality = ASSET_DIR / "code_quality.png"
    code_face_align = ASSET_DIR / "code_face_align.png"
    code_features = ASSET_DIR / "code_features.png"
    code_classifier = ASSET_DIR / "code_classifier.png"
    code_intensity = ASSET_DIR / "code_intensity.png"
    code_temporal = ASSET_DIR / "code_temporal_reliability.png"
    web_image = ASSET_DIR / "web_image_result.png"
    web_speech = ASSET_DIR / "web_speech_result.png"
    web_evaluation = ASSET_DIR / "web_evaluation_result.png"
    web_methods = ASSET_DIR / "web_methods_result.png"
    ai_interaction = ASSET_DIR / "ai_interaction.png"
    _generate_flowchart(flow)
    _generate_ckplus_chart(counts)
    _generate_first_image_figure(first_image)
    _generate_confusion_figure(confusion)
    _generate_intensity_distribution(intensity)
    _generate_temporal_ablation_chart(temporal)
    return {
        "flow": flow,
        "ckplus": counts,
        "first_ckplus": first_image,
        "confusion": confusion,
        "intensity_spearman": intensity,
        "temporal_ablation": temporal,
        "code_quality": code_quality,
        "code_face_align": code_face_align,
        "code_features": code_features,
        "code_classifier": code_classifier,
        "code_intensity": code_intensity,
        "code_temporal_reliability": code_temporal,
        "web_image": web_image,
        "web_speech": web_speech,
        "web_evaluation": web_evaluation,
        "web_methods": web_methods,
        "ai_interaction": ai_interaction,
    }


def _add_inline_runs(paragraph, text: str, body_size: float = 11, indent: bool = True):
    if not indent:
        paragraph.paragraph_format.first_line_indent = Pt(0)
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            _set_run_font(run, HEADING_FONT, body_size, True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            _set_run_font(run, "Consolas", body_size - 0.5)
            run.font.color.rgb = RGBColor(38, 74, 110)
        else:
            run = paragraph.add_run(part)
            _set_run_font(run, BODY_FONT, body_size)


def _add_table(document: Document, rows: list[list[str]]):
    if not rows:
        return
    column_count = max(len(row) for row in rows)
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    widths = _table_widths(normalized)
    table = document.add_table(rows=len(normalized), cols=column_count)
    table.autofit = False
    table.alignment = 1
    _set_table_borders(table)
    _set_repeat_table_header(table.rows[0])

    for row_index, row in enumerate(normalized):
        for col_index, text in enumerate(row):
            cell = table.cell(row_index, col_index)
            _set_cell_width(cell, widths[col_index])
            cell_margin = 45 if len(normalized) >= 8 and column_count == 3 else 90
            _set_cell_margins(cell, top=cell_margin, bottom=cell_margin)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = _clear_cell(cell)
            paragraph.paragraph_format.line_spacing = 1.08
            paragraph.paragraph_format.space_after = Pt(0)
            if row_index == 0:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _set_cell_shading(cell, NAVY)
                run = paragraph.add_run(text.strip())
                _set_run_font(run, HEADING_FONT, 9.5, True)
                run.font.color.rgb = RGBColor(255, 255, 255)
            else:
                _set_cell_shading(cell, "FFFFFF" if row_index % 2 else PALE_BLUE)
                short = len(text.strip()) <= 8
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER if short else WD_ALIGN_PARAGRAPH.LEFT
                )
                _add_inline_runs(paragraph, text.strip(), body_size=9.5, indent=False)
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 1.0
    spacer.paragraph_format.first_line_indent = Pt(0)


def _table_widths(rows: list[list[str]]) -> list[float]:
    cols = len(rows[0])
    if cols == 2:
        return [1.65, 5.13]
    if cols == 3:
        return [1.1, 4.72, 0.96]
    return [6.78 / cols] * cols


def _add_figure(document: Document, path: Path, caption: str, width_inches: float):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(5)
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.keep_with_next = True
    run = paragraph.add_run()
    run.add_picture(str(path), width=Inches(width_inches))

    cap = document.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Pt(0)
    cap.paragraph_format.space_after = Pt(8)
    cap.paragraph_format.line_spacing = 1.0
    cap.paragraph_format.keep_together = True
    run = cap.add_run(caption)
    _set_run_font(run, BODY_FONT, 9.3)
    run.italic = True


def _add_cover(document: Document):
    for _ in range(2):
        document.add_paragraph()
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(18)
    title.paragraph_format.space_after = Pt(14)
    title_p_pr = title._p.get_or_add_pPr()
    for border in list(title_p_pr.findall(qn("w:pBdr"))):
        title_p_pr.remove(border)
    run = title.add_run("演讲之镜")
    _set_run_font(run, HEADING_FONT, 24, True)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.first_line_indent = Pt(0)
    subtitle.paragraph_format.space_after = Pt(12)
    run = subtitle.add_run("基于个人基线与表情强度时序反馈的演讲表达训练系统")
    _set_run_font(run, HEADING_FONT, 15, True)

    line = document.add_paragraph()
    line.alignment = WD_ALIGN_PARAGRAPH.CENTER
    line.paragraph_format.first_line_indent = Pt(0)
    line.paragraph_format.space_after = Pt(46)
    run = line.add_run("数字图像处理期末大作业 · 实验报告修订版")
    _set_run_font(run, BODY_FONT, 12)

    table = document.add_table(rows=4, cols=2)
    table.alignment = 1
    table.autofit = False
    _set_table_borders(table)
    values = [
        ("姓    名", "待填写"),
        ("班    级", "待填写"),
        ("学    号", "待填写"),
        ("日    期", "2026 年 12 月"),
    ]
    for row, (label, value) in zip(table.rows, values):
        for idx, text in enumerate((label, value)):
            cell = row.cells[idx]
            _set_cell_width(cell, 1.55 if idx == 0 else 2.85)
            _set_cell_margins(cell, top=120, bottom=120)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = _clear_cell(cell)
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            _set_cell_shading(cell, "F4F6F8" if idx == 0 else "FFFFFF")
            run = paragraph.add_run(text)
            _set_run_font(run, BODY_FONT, 11, idx == 0)

    note = document.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    note.paragraph_format.first_line_indent = Pt(0)
    note.paragraph_format.space_before = Pt(38)
    run = note.add_run("系统分析可见表情表达变化，不判断真实心理状态")
    _set_run_font(run, BODY_FONT, 10.5)
    run.font.color.rgb = RGBColor(70, 70, 70)
    document.add_page_break()


def _add_contents(document: Document, headings: list[str]):
    heading = document.add_paragraph("目录", style="Heading 1")
    heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    heading.paragraph_format.space_after = Pt(12)
    for text in headings:
        p = document.add_paragraph()
        p.paragraph_format.first_line_indent = Pt(0)
        p.paragraph_format.left_indent = Pt(8)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        run = p.add_run(text.replace("**", ""))
        _set_run_font(run, BODY_FONT, 10.5)
    document.add_page_break()


def _parse_table(lines: list[str], start: int):
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        raw = lines[index].strip().strip("|")
        cells = [cell.strip() for cell in raw.split("|")]
        if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            rows.append(cells)
        index += 1
    return rows, index


def _build_document(assets: dict[str, Path]):
    lines = SOURCE_MD.read_text(encoding="utf-8").splitlines()
    first_break = lines.index("{{PAGEBREAK}}")
    body_lines = lines[first_break + 1 :]
    headings = [
        line[2:].strip()
        for line in body_lines
        if line.startswith("# ") and not line.startswith("## ")
    ]

    document = Document()
    _configure_document(document)
    _add_cover(document)
    _add_contents(document, headings)

    index = 0
    paragraph_buffer: list[str] = []

    def flush_paragraph():
        if not paragraph_buffer:
            return
        text = " ".join(part.strip() for part in paragraph_buffer if part.strip())
        paragraph_buffer.clear()
        if not text:
            return
        paragraph = document.add_paragraph()
        _add_inline_runs(paragraph, text)

    while index < len(body_lines):
        raw = body_lines[index]
        line = raw.strip()
        if not line:
            flush_paragraph()
            index += 1
            continue
        if line == "{{PAGEBREAK}}":
            flush_paragraph()
            document.add_page_break()
            index += 1
            continue
        if line.startswith("{{FIGURE:"):
            flush_paragraph()
            name = line[len("{{FIGURE:") : -2]
            if name == "flow":
                _add_figure(
                    document,
                    assets["flow"],
                    "图 1  演讲之镜系统总体流程",
                    6.35,
                )
            elif name == "ckplus":
                _add_figure(
                    document,
                    assets["ckplus"],
                    "图 2  CK+ 七类表情序列数量（本地标签文件统计）",
                    6.20,
                )
            elif name == "first_ckplus":
                _add_figure(
                    document,
                    assets["first_ckplus"],
                    "图 4  CK+ 首图的人脸框、68 点与对齐结果",
                    6.55,
                )
            elif name == "code_quality":
                _add_figure(
                    document,
                    assets["code_quality"],
                    "图 3  图像质量统计与 Laplacian 清晰度检测代码",
                    6.20,
                )
            elif name == "code_face_align":
                _add_figure(
                    document,
                    assets["code_face_align"],
                    "图 5  dlib 人脸检测、68 点检测与双眼对齐代码",
                    6.45,
                )
            elif name == "code_features":
                _add_figure(
                    document,
                    assets["code_features"],
                    "图 6  HOG、LBP 与几何特征代码",
                    6.00,
                )
            elif name == "code_classifier":
                _add_figure(
                    document,
                    assets["code_classifier"],
                    "图 7  表情 SVM 推理与置信度门控代码",
                    6.30,
                )
            elif name == "code_intensity":
                _add_figure(
                    document,
                    assets["code_intensity"],
                    "图 8  弱监督标签、随机森林强度与融合代码",
                    6.45,
                )
            elif name == "confusion":
                _add_figure(
                    document,
                    assets["confusion"],
                    "图 12  旧模型与 dlib 域一致改进模型的七类测试混淆矩阵",
                    6.40,
                )
            elif name == "intensity_spearman":
                _add_figure(
                    document,
                    assets["intensity_spearman"],
                    "图 9  35 条测试序列的弱强度 Spearman 分布",
                    6.35,
                )
            elif name == "code_temporal_reliability":
                _add_figure(
                    document,
                    assets["code_temporal_reliability"],
                    "图 10  个人稳健基线与可靠性门控代码",
                    6.45,
                )
            elif name == "temporal_ablation":
                _add_figure(
                    document,
                    assets["temporal_ablation"],
                    "图 11  四种时序处理策略的 CK+ 弱标签代理比较",
                    5.60,
                )
            elif name == "web_image":
                _add_figure(
                    document,
                    assets["web_image"],
                    "图 13  图片分析页的 CK+ 示例与完整输出",
                    6.45,
                )
            elif name == "web_speech":
                _add_figure(
                    document,
                    assets["web_speech"],
                    "图 14  演讲训练页的短测试视频、基线与强度曲线",
                    6.45,
                )
            elif name == "web_evaluation":
                _add_figure(
                    document,
                    assets["web_evaluation"],
                    "图 15  CK+ 评价页的分类指标与混淆矩阵",
                    6.45,
                )
            elif name == "web_methods":
                _add_figure(
                    document,
                    assets["web_methods"],
                    "图 16  方法与失败案例页的课程知识和外部模块边界",
                    6.45,
                )
            elif name == "ai_interaction":
                _add_figure(
                    document,
                    assets["ai_interaction"],
                    "图 17  根据项目对话记录整理的 AI 协作交流摘录",
                    6.35,
                )
            index += 1
            continue
        if line.startswith("|"):
            flush_paragraph()
            rows, index = _parse_table(body_lines, index)
            _add_table(document, rows)
            continue
        if line.startswith("### "):
            flush_paragraph()
            document.add_heading(line[4:], level=3)
            index += 1
            continue
        if line.startswith("## "):
            flush_paragraph()
            if line[3:] != "基于个人基线与表情强度时序反馈的演讲表达训练系统":
                document.add_heading(line[3:], level=2)
            index += 1
            continue
        if line.startswith("# "):
            flush_paragraph()
            document.add_heading(line[2:], level=1)
            index += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            flush_paragraph()
            paragraph = document.add_paragraph(style="List Number")
            _add_inline_runs(paragraph, re.sub(r"^\d+\.\s+", "", line), indent=False)
            index += 1
            continue
        if line.startswith("- "):
            flush_paragraph()
            paragraph = document.add_paragraph(style="List Bullet")
            _add_inline_runs(paragraph, line[2:], indent=False)
            index += 1
            continue
        paragraph_buffer.append(raw)
        index += 1

    flush_paragraph()
    for paragraph in reversed(document.paragraphs):
        if paragraph.text.strip():
            break
        if paragraph._p.findall(".//" + qn("w:drawing")):
            break
        parent = paragraph._p.getparent()
        if parent is not None:
            parent.remove(paragraph._p)
    document.save(OUTPUT_DOCX)


def main():
    assets = _ensure_assets()
    _build_document(assets)
    print(f"Created: {OUTPUT_DOCX}")
    print(f"Assets: {ASSET_DIR}")


if __name__ == "__main__":
    main()
