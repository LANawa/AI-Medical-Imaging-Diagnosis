"""诊断报告文档：网页展示（档案模板）+ PDF 导出"""
from __future__ import annotations

import base64
import html
import io
import json
import os
import re
from pathlib import Path

from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from agent.diagnosis_agent import generate_treatment_plan
from knowledge.exam_config import REPORT_TITLES
from knowledge.knowledge_base import search_knowledge

# (label, indent)  — indent=True 表示首行缩进两字
ContentLine = tuple[str, bool]

ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_image_path(record: dict) -> Path | None:
    raw = (record.get("image_path") or "").strip()
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = ROOT / raw
    return path if path.is_file() else None


def _report_image_data_uri(path: Path, max_width: int = 720) -> str | None:
    """压缩后嵌入 HTML/打印页，避免原图过大。"""
    try:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        w, h = img.size
        if w > max_width:
            nh = max(1, int(h * max_width / w))
            img = img.resize((max_width, nh), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def _compose_image_section_html(record: dict) -> str:
    path = _resolve_image_path(record)
    if not path:
        return ""
    data_uri = _report_image_data_uri(path)
    if not data_uri:
        return ""
    name = html.escape(path.name)
    return (
        '<div class="archive-section report-image-section">'
        '<div class="archive-label">影像附件：</div>'
        f'<div class="report-image-wrap">'
        f'<img class="report-image" src="{data_uri}" alt="分析影像" />'
        f'<div class="report-image-caption">{name}</div>'
        "</div></div>"
    )


def _pdf_image_flowable(path: Path, max_width: float, max_height: float):
    """PDF 中按比例缩放影像，同时限制宽高不超出页面可用区域。"""
    try:
        rl_img = RLImage(str(path))
        iw, ih = rl_img.imageWidth, rl_img.imageHeight
        if iw <= 0 or ih <= 0:
            return None
        scale = min(max_width / iw, max_height / ih)
        rl_img.drawWidth = iw * scale
        rl_img.drawHeight = ih * scale
        return rl_img
    except Exception:
        return None


def _parse_ai(record: dict) -> dict:
    raw = record.get("ai_diagnosis")
    if not raw:
        return {}
    try:
        return json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        return {}


def _confirmed_disease(record: dict) -> str:
    ai = _parse_ai(record)
    return (record.get("doctor_verified") or ai.get("top_prediction") or "正常").strip()


def _header_parts(record: dict) -> tuple[str, str, str]:
    name = str(record.get("patient_name") or "未知")
    gender = str(record.get("gender") or "")
    age = record.get("patient_age")
    age_text = f"{age}岁" if age is not None and age != "" else ""
    return name, gender, age_text


def _plain_text(lines: list[ContentLine]) -> str:
    return "\n".join(t for t, _ in lines if t)


def compose_symptoms_lines(record: dict) -> list[ContentLine]:
    text = (record.get("symptoms") or "").strip() or "（空白）"
    return [(text, True)]


def compose_preliminary_lines(record: dict) -> list[ContentLine]:
    text = (record.get("preliminary_diagnosis") or "").strip() or "（空白）"
    return [(text, True)]


def compose_ai_analysis_lines(record: dict) -> list[ContentLine]:
    """AI分析：模型结果 + 辅助诊断块 + 诊断依据"""
    lines: list[ContentLine] = []
    ai = _parse_ai(record)
    disease = ai.get("top_prediction", "")
    confidence = ai.get("confidence", 0)
    probs = ai.get("disease_probs") or {}

    # 优先解析已存的 analysis_result
    raw_analysis = (record.get("analysis_result") or "").strip()
    if raw_analysis:
        parsed = _parse_stored_analysis(raw_analysis)
        lines.extend(parsed)
    elif ai:
        lines.append((f"主要诊断：{disease}", False))
        lines.append((f"置信度：{confidence:.1%}", True))
        if probs:
            lines.append(("疾病概率分布：", True))
            for name, prob in probs.items():
                lines.append((f"{name}：{prob:.1%}", True))

    # === AI辅助诊断结果 === 与诊断依据（归入 AI 分析，不归入治疗建议）
    if ai and disease:
        lines.append(("=== AI辅助诊断结果 ===", True))
        lines.append((f"主要诊断：{disease}", True))
        lines.append((f"置信度：{confidence:.2%}", True))
        lines.append(("诊断依据：", True))
        lines.append((search_knowledge(disease), True))

    if not lines:
        lines.append(("（空白）", True))
    return lines


def _parse_stored_analysis(text: str) -> list[ContentLine]:
    """解析 analysis_result 字段，主要诊断不缩进，其后首行缩进"""
    lines: list[ContentLine] = []
    after_main = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("主要诊断"):
            lines.append((line, False))
            after_main = True
        elif line.startswith("疾病概率分布"):
            lines.append((line, True))
        elif line.startswith("·") or line.startswith("  ·"):
            lines.append((line.lstrip("·").strip(), True))
        elif after_main:
            lines.append((line, True))
        else:
            lines.append((line, False))
    return lines


def compose_doctor_confirm_lines(record: dict) -> list[ContentLine]:
    """医生确认：确诊病种 + 审核意见"""
    lines: list[ContentLine] = []
    verified = (record.get("doctor_verified") or "").strip()
    if verified:
        lines.append((f"确认诊断：{verified}", False))
    notes = (record.get("doctor_notes") or "").strip()
    lines.append((notes if notes else "暂无", True))
    return lines


def _strip_medication_lines(text: str) -> str:
    """去掉历史建议中的用药行，仅保留随访与处置建议。"""
    kept = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("用药："):
            continue
        kept.append(line)
    return "\n".join(kept)


def compose_treatment_lines(record: dict) -> list[ContentLine]:
    """治疗建议：AI 根据确诊病种给出随访与处置建议（不含用药）。"""
    stored = _strip_medication_lines((record.get("diagnosis_suggestion") or "").strip())
    if stored and not _is_legacy_mixed_suggestion(stored):
        return _parse_treatment_only(stored)

    disease = _confirmed_disease(record)
    plan = generate_treatment_plan(disease, record.get("doctor_verified") or "")
    lines: list[ContentLine] = []
    for part in plan.splitlines():
        part = part.strip()
        if part:
            lines.append((part, True))
    return lines or [("（空白）", True)]


def _is_legacy_mixed_suggestion(text: str) -> bool:
    markers = ("=== AI辅助诊断结果 ===", "诊断依据：", "影像描述原文")
    return any(m in text for m in markers)


def _parse_treatment_only(text: str) -> list[ContentLine]:
    """从旧版混合文本中提取治疗相关内容"""
    lines: list[ContentLine] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("影像描述原文"):
            continue
        if line.startswith("=== AI") or line.startswith("主要诊断") or line.startswith("置信度"):
            continue
        if line.startswith("诊断依据："):
            continue
        if any(line.startswith(x) for x in ("影像特征", "鉴别诊断", "未见明确")):
            continue
        if line.startswith("进一步建议："):
            lines.append(("建议：" + line.replace("进一步建议：", "").strip(), True))
            continue
        if line.startswith("用药："):
            continue
        if line.startswith(("建议：", "进一步建议")):
            lines.append((line, True))
    if lines:
        return lines
    disease = "正常"
    plan = generate_treatment_plan(disease)
    return [(p, True) for p in plan.splitlines() if p.strip()]


def _lines_to_html(lines: list[ContentLine]) -> str:
    parts = []
    for text, indent in lines:
        cls = "report-indent" if indent else "report-line"
        parts.append(f'<p class="{cls}">{html.escape(text)}</p>')
    return "".join(parts)


def _section_html(label: str, lines: list[ContentLine], bold: bool = False) -> str:
    cls = "archive-label bold" if bold else "archive-label"
    return (
        f'<div class="archive-section">'
        f'<div class="{cls}">{html.escape(label)}</div>'
        f'<div class="archive-block">{_lines_to_html(lines)}</div>'
        f"</div>"
    )


def _exam_meta_html(record: dict) -> str:
    exam_type = record.get("exam_type") or "胸部CT"
    title = REPORT_TITLES.get(exam_type, "医学影像诊断报告")
    exam_no = record.get("exam_no") or "—"
    body_part = record.get("exam_body_part") or "—"
    exam_time = record.get("exam_time") or (record.get("created_at") or "")[:10] or "—"
    return (
        f'<div class="report-exam-title">{html.escape(title)}</div>'
        f'<div class="report-exam-meta">'
        f"检查号：{html.escape(str(exam_no))} &nbsp;|&nbsp; "
        f"检查部位：{html.escape(str(body_part))} &nbsp;|&nbsp; "
        f"检查时间：{html.escape(str(exam_time))}"
        f"</div>"
    )


def render_report_html(record: dict) -> str:
    name, gender, age_text = _header_parts(record)
    body = (
        _section_html("症状描述：", compose_symptoms_lines(record))
        + _section_html("初步判断：", compose_preliminary_lines(record))
        + _section_html("AI分析：", compose_ai_analysis_lines(record), bold=True)
        + _section_html("医生确认：", compose_doctor_confirm_lines(record))
        + _section_html("治疗建议：", compose_treatment_lines(record))
    )
    return (
        f'<div class="archive-doc report-doc" id="report-print-area">'
        f"{_exam_meta_html(record)}"
        f'<div class="archive-header">'
        f"<span>{html.escape(name)}</span>"
        f'<span class="sep">|</span>'
        f"<span>{html.escape(gender)}</span>"
        f'<span class="sep">|</span>'
        f"<span>{html.escape(age_text)}</span>"
        f"</div>"
        f'<hr class="archive-divider">'
        f"{body}"
        f"{_compose_image_section_html(record)}"
        f'<div class="report-footer">本报告由 AI 辅助生成，最终诊断请以医生意见为准。</div>'
        f"</div>"
    )


PRINT_DOCUMENT_CSS = """
@page { size: A4; margin: 18mm 22mm; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
    font-family: "Microsoft YaHei", "SimSun", "PingFang SC", sans-serif;
    background: #ffffff;
    color: #4b5563;
    font-size: 14px;
    line-height: 1.6;
}
body { padding: 0; }
.archive-doc {
    background: #ffffff;
    border: none;
    border-radius: 0;
    box-shadow: none;
    padding: 0;
    margin: 0;
    max-width: 100%;
}
.report-exam-title {
    text-align: center;
    font-size: 18px;
    font-weight: 600;
    color: #1a3a5c;
    margin-bottom: 8px;
}
.report-exam-meta {
    text-align: center;
    font-size: 13px;
    color: #64748b;
    margin-bottom: 20px;
}
.archive-header {
    text-align: center;
    font-size: 22px;
    color: #1f2937;
    letter-spacing: 1px;
    margin-bottom: 20px;
    line-height: 1.6;
}
.archive-header span { font-size: 22px; font-weight: 500; }
.archive-header .sep { margin: 0 14px; color: #9ca3af; font-weight: 300; }
.archive-divider {
    border: none;
    border-top: 1px solid #d1d5db;
    margin: 0 0 28px 0;
}
.archive-section { margin-bottom: 24px; }
.archive-label { font-size: 15px; color: #374151; margin-bottom: 6px; }
.archive-label.bold { font-weight: 700; }
.archive-block { font-size: 15px; color: #4b5563; line-height: 1.9; }
.archive-block .report-line,
.archive-block .report-indent { margin: 0 0 6px 0; padding: 0; }
.archive-block .report-indent { text-indent: 2em; }
.report-footer {
    margin-top: 32px;
    padding-top: 16px;
    border-top: 1px dashed #e5e7eb;
    font-size: 13px;
    color: #94a3b8;
    text-align: center;
}
.report-image-section { margin-top: 28px; page-break-inside: avoid; }
.report-image-wrap { text-align: center; margin-top: 8px; }
.report-image {
    max-width: 100%;
    max-height: 480px;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    background: #f8fafc;
}
.report-image-caption {
    margin-top: 8px;
    font-size: 12px;
    color: #94a3b8;
}
@media print {
    html, body { background: #fff; }
    .archive-doc { page-break-inside: avoid; }
}
"""


def build_print_document(record: dict) -> str:
    """独立打印页 HTML，版式与 PDF 导出一致"""
    exam_type = record.get("exam_type") or "胸部CT"
    title = REPORT_TITLES.get(exam_type, "医学影像诊断报告")
    content = render_report_html(record)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html.escape(title)}</title>
<style>{PRINT_DOCUMENT_CSS}</style>
</head>
<body>
{content}
</body>
</html>"""


def trigger_print_preview(record: dict) -> None:
    """新窗口打开报告并调起打印预览（仅报告内容，与 PDF 同版式）"""
    import streamlit.components.v1 as components

    doc = build_print_document(record)
    b64 = base64.b64encode(doc.encode("utf-8")).decode("ascii")
    components.html(
        f"""
        <script>
        (function() {{
            function decodeB64Utf8(b64) {{
                var binary = atob(b64);
                var bytes = new Uint8Array(binary.length);
                for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
                return new TextDecoder("utf-8").decode(bytes);
            }}
            try {{
                var html = decodeB64Utf8("{b64}");
                var w = window.open("", "_blank", "width=820,height=900,scrollbars=yes");
                if (!w) {{
                    alert("请允许浏览器弹出窗口，以便打开打印预览");
                    return;
                }}
                w.document.open();
                w.document.write(html);
                w.document.close();
                var doPrint = function() {{
                    w.focus();
                    w.print();
                }};
                w.onload = function() {{ setTimeout(doPrint, 350); }};
                setTimeout(doPrint, 500);
            }} catch (e) {{
                console.error("打印预览失败", e);
                alert("打印预览打开失败，请使用导出 PDF");
            }}
        }})();
        </script>
        """,
        height=0,
    )


def build_report_plaintext(record: dict) -> str:
    name, gender, age_text = _header_parts(record)
    sections = [
        ("症状描述：", compose_symptoms_lines(record)),
        ("初步判断：", compose_preliminary_lines(record)),
        ("AI分析：", compose_ai_analysis_lines(record)),
        ("医生确认：", compose_doctor_confirm_lines(record)),
        ("治疗建议：", compose_treatment_lines(record)),
    ]
    lines = [f"{name} | {gender} | {age_text}", ""]
    for label, content_lines in sections:
        lines.append(label)
        for text, indent in content_lines:
            prefix = "　　" if indent else ""
            lines.append(f"{prefix}{text}")
        lines.append("")
    img_path = _resolve_image_path(record)
    if img_path:
        lines.append("影像附件：")
        lines.append(f"　　{img_path.name}")
        lines.append("")
    lines.append("本报告由 AI 辅助生成，最终诊断请以医生意见为准。")
    return "\n".join(lines)


def _register_chinese_font() -> str:
    if "CNFont" in pdfmetrics.getRegisteredFontNames():
        return "CNFont"
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windir / "Fonts" / "msyh.ttc",
        windir / "Fonts" / "msyhbd.ttc",
        windir / "Fonts" / "simsun.ttc",
        windir / "Fonts" / "simhei.ttf",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            pdfmetrics.registerFont(TTFont("CNFont", str(path), subfontIndex=0))
            return "CNFont"
        except Exception:
            continue
    return "Helvetica"


def _pdf_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )


def generate_pdf_bytes(record: dict) -> bytes:
    font_name = _register_chinese_font()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=24 * mm,
        rightMargin=24 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    header_style = ParagraphStyle(
        "Header", fontName=font_name, fontSize=14, leading=20, alignment=TA_CENTER, spaceAfter=10
    )
    label_style = ParagraphStyle(
        "Label", fontName=font_name, fontSize=11, leading=16, spaceBefore=10, spaceAfter=4
    )
    label_bold_style = ParagraphStyle(
        "LabelBold", fontName=font_name, fontSize=11, leading=16, spaceBefore=10, spaceAfter=4
    )
    line_style = ParagraphStyle(
        "Line", fontName=font_name, fontSize=10.5, leading=18, leftIndent=0, spaceAfter=2
    )
    indent_style = ParagraphStyle(
        "Indent", fontName=font_name, fontSize=10.5, leading=18, firstLineIndent=21, spaceAfter=2
    )
    footer_style = ParagraphStyle(
        "Footer", fontName=font_name, fontSize=9, leading=14, textColor="#64748b", spaceBefore=16
    )

    name, gender, age_text = _header_parts(record)
    story = [
        Paragraph(
            f"{_pdf_escape(name)} &nbsp;|&nbsp; {_pdf_escape(gender)} &nbsp;|&nbsp; {_pdf_escape(age_text)}",
            header_style,
        ),
        Spacer(1, 4),
        Paragraph("<font color='#d1d5db'>————————————————————————————————————————</font>", header_style),
        Spacer(1, 6),
    ]

    sections = [
        ("症状描述：", compose_symptoms_lines(record), False),
        ("初步判断：", compose_preliminary_lines(record), False),
        ("AI分析：", compose_ai_analysis_lines(record), True),
        ("医生确认：", compose_doctor_confirm_lines(record), False),
        ("治疗建议：", compose_treatment_lines(record), False),
    ]
    for label, content_lines, bold in sections:
        style = label_bold_style if bold else label_style
        tag = f"<b>{_pdf_escape(label)}</b>" if bold else _pdf_escape(label)
        story.append(Paragraph(tag, style))
        for text, indent in content_lines:
            story.append(Paragraph(_pdf_escape(text), indent_style if indent else line_style))

    img_path = _resolve_image_path(record)
    if img_path:
        story.append(PageBreak())
        story.append(Paragraph(_pdf_escape("影像附件："), label_style))
        max_img_w = doc.width
        max_img_h = min(doc.height * 0.72, 230 * mm)
        rl_img = _pdf_image_flowable(img_path, max_img_w, max_img_h)
        if rl_img:
            story.append(Spacer(1, 4))
            story.append(rl_img)
            story.append(Spacer(1, 6))

    story.append(
        Paragraph(_pdf_escape("本报告由 AI 辅助生成，最终诊断请以医生意见为准。"), footer_style)
    )
    doc.build(story)
    return buffer.getvalue()


def pdf_filename(record: dict, record_id: int | None = None) -> str:
    name = str(record.get("patient_name") or "患者").strip()
    rid = record_id or record.get("id") or ""
    safe = re.sub(r'[^\w.\-]', "", name, flags=re.UNICODE) or "report"
    return f"诊断报告_{safe}_{rid}.pdf"
