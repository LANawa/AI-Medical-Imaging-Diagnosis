import json
import mimetypes
import time
from pathlib import Path

import requests
import streamlit as st

from agent.diagnosis_agent import format_differential_diagnosis, generate_diagnosis_suggestion
from database.db import update_record
from frontend.components.layout import go_to
from knowledge.exam_config import get_disease_classes
from nlp.text_preprocess import format_lesion_text

API_BASE = "http://127.0.0.1:8000"
ANALYSIS_FAILED = "图片未正常分析"
IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


def _format_analysis_result(ai_result: dict, wf: dict) -> str:
    analysis_ok = ai_result.get("analysis_ok", True)
    disease = ai_result.get("top_prediction", ANALYSIS_FAILED)
    confidence = ai_result.get("confidence", 0.0)
    coarse = ai_result.get("coarse_prediction", "")
    coarse_conf = ai_result.get("coarse_confidence", 0.0)

    lines = [f"主要诊断：{disease}", f"置信度：{confidence:.1%}"]

    passes = ai_result.get("analysis_passes", 0)
    infer_sec = ai_result.get("analysis_duration_sec", 0)
    steps = ai_result.get("analysis_steps") or []
    if passes:
        lines.append(f"深度分析：{passes} 次集成推理，耗时 {infer_sec:.1f} 秒")
    summary_steps = [
        s.get("step", "")
        for s in steps
        if s.get("step") and not s["step"].startswith("[")
    ]
    if summary_steps:
        lines.extend(["", "分析步骤："])
        for step_text in summary_steps:
            lines.append(f"  · {step_text}")

    if analysis_ok and coarse and coarse != disease:
        lines.append(f"模型粗分类：{coarse}（{coarse_conf:.1%}）")

    text_sup = ai_result.get("text_support") or {}
    if text_sup.get("text_used"):
        lines.extend(["", "描述文本辅助："])
        lines.append(
            f"文本提示：{text_sup.get('text_top', '—')}（{text_sup.get('text_confidence', 0):.1%}）"
        )
        lines.append(
            f"影像权重 {text_sup.get('image_weight', 0.78):.0%} ｜ "
            f"文本权重 {text_sup.get('text_weight', 0.22):.0%}"
        )
        note = text_sup.get("decision_note")
        if note:
            lines.append(note)

    lines.extend(["", "疾病概率分布："])
    if analysis_ok:
        for name, prob in ai_result.get("disease_probs", {}).items():
            if prob > 0.001:
                lines.append(f"{name}：{prob:.1%}")
    else:
        lines.append(f"{ANALYSIS_FAILED}：—")

    findings = ai_result.get("imaging_findings") or []
    if analysis_ok and findings:
        lines.extend(["", "影像所见："])
        for item in findings:
            lines.append(f"· {item}")

    lesion = ai_result.get("lesion_info") or {}
    lines.extend(["", "病变识别：", format_lesion_text(lesion)])

    keywords = ai_result.get("keywords") or []
    if keywords:
        lines.extend(["", f"关键词：{', '.join(keywords)}"])

    if analysis_ok and disease != ANALYSIS_FAILED:
        diff = ai_result.get("differential") or []
        if diff:
            lines.extend(["", "鉴别诊断："])
            lines.extend([f"需与 {d} 鉴别" for d in diff])
        else:
            diff_text = format_differential_diagnosis(disease)
            if diff_text and diff_text != "无需特殊鉴别":
                lines.extend(["", "鉴别诊断：", diff_text])

    reasoning = ai_result.get("clinical_reasoning", "")
    lines.extend(["", "诊断依据："])
    if analysis_ok and disease != ANALYSIS_FAILED:
        lines.append(reasoning or "请结合临床进一步评估。")
    else:
        lines.append(f"影像特征：{ANALYSIS_FAILED}。鉴别诊断：{ANALYSIS_FAILED}。")

    kb = ai_result.get("knowledge_support") or {}
    if analysis_ok and kb:
        lines.extend(["", "医学知识库："])
        if kb.get("features"):
            lines.append(f"影像特征：{kb['features']}")
        if kb.get("diagnostic_criteria"):
            lines.append(f"诊断标准：{kb['diagnostic_criteria']}")
        if kb.get("treatment"):
            lines.append(f"治疗原则：{kb['treatment']}")

    similar = ai_result.get("similar_cases") or []
    if analysis_ok and similar:
        lines.extend(["", "相似典型案例："])
        for i, c in enumerate(similar[:3], 1):
            lines.append(f"{i}. [{c.get('diagnosis','')}] {c.get('description','')[:100]}")

    return "\n".join(lines)


def _failed_result(exam_type: str, error: str) -> dict:
    classes = get_disease_classes(exam_type)
    return {
        "analysis_ok": False,
        "top_prediction": ANALYSIS_FAILED,
        "confidence": 0.0,
        "disease_probs": {c: 0.0 for c in classes},
        "keywords": [ANALYSIS_FAILED],
        "lesion_info": {
            "locations": [ANALYSIS_FAILED],
            "natures": [ANALYSIS_FAILED],
            "sizes": [ANALYSIS_FAILED],
            "count": ANALYSIS_FAILED,
        },
        "imaging_findings": [ANALYSIS_FAILED],
        "clinical_reasoning": f"影像特征：{ANALYSIS_FAILED}。鉴别诊断：{ANALYSIS_FAILED}。",
        "differential": [],
        "language": "zh",
        "exam_type": exam_type,
        "mode": "image_failed",
        "error": error,
    }


def _call_image_api(wf: dict) -> dict:
    exam_type = wf.get("exam_type", "胸部CT")
    image_path = wf.get("image_path", "")

    if not image_path or not Path(image_path).exists():
        return _failed_result(exam_type, "未找到上传的影像文件，请返回影像上传页重新上传")

    path = Path(image_path)
    mime = IMAGE_MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "image/png"

    with open(path, "rb") as img_f:
        resp = requests.post(
            f"{API_BASE}/diagnose_image",
            files={"file": (path.name, img_f, mime)},
            data={
                "exam_type": exam_type,
                "exam_body_part": wf.get("exam_body_part", ""),
                "description": wf.get("description", ""),
            },
            timeout=300,
        )
    if resp.status_code == 503:
        return _failed_result(exam_type, "图像模型未训练，请先运行 train.bat")
    resp.raise_for_status()
    result = resp.json()
    result.setdefault("mode", "image")
    result.setdefault("analysis_ok", result.get("top_prediction") != ANALYSIS_FAILED)
    return result


def _run_analysis(wf: dict) -> dict:
    progress_bar = st.progress(0)
    status_text = st.empty()
    t0 = time.time()

    status_text.markdown(
        "<div class='status-center'>"
        "深度分析中：多视图拆分 · 5 种尺度 · 原图/翻转/裁剪/旋转 集成推理..."
        "</div>",
        unsafe_allow_html=True,
    )
    progress_bar.progress(0.1)

    try:
        ai_result = _call_image_api(wf)
    except Exception as e:
        ai_result = _failed_result(wf.get("exam_type", "胸部CT"), str(e))

    steps = ai_result.get("analysis_steps") or []
    passes = ai_result.get("analysis_passes", 0)
    infer_sec = ai_result.get("analysis_duration_sec", 0)
    if steps:
        step_lines = "<br>".join(
            f"&nbsp;&nbsp;· {s['step']}"
            for s in steps
            if s.get("step") and not s["step"].startswith("[")
        )
        status_text.markdown(
            f"<div class='status-center'>"
            f"<b>完成 {passes} 次模型推理（{infer_sec:.1f} 秒）</b><br>{step_lines}"
            f"</div>",
            unsafe_allow_html=True,
        )
    progress_bar.progress(0.95)

    duration = round(time.time() - t0, 2)
    suggestion = generate_diagnosis_suggestion(ai_result)
    analysis_text = _format_analysis_result(ai_result, wf)

    progress_bar.progress(1.0)
    if ai_result.get("analysis_ok"):
        status_text.markdown("<div class='status-center'>✅ 图像 AI 分析完成，正在跳转...</div>", unsafe_allow_html=True)
    else:
        status_text.markdown(
            f"<div class='status-center'>⚠️ {ANALYSIS_FAILED}，正在跳转...</div>",
            unsafe_allow_html=True,
        )
    time.sleep(0.8)

    return {
        "ai_result": ai_result,
        "analysis_result": analysis_text,
        "diagnosis_suggestion": suggestion,
        "analysis_duration_sec": duration,
    }


def render():
    wf = st.session_state.workflow
    if not wf.get("record_id"):
        st.warning("请先完成患者信息录入")
        if st.button("前往患者录入", use_container_width=True):
            go_to("patient_input")
        return

    if not wf.get("image_path") or not Path(wf.get("image_path", "")).exists():
        st.warning("请先上传影像图片（本系统仅支持图像 AI 分析）")
        if st.button("前往影像上传", use_container_width=True):
            go_to("image_upload")
        return

    st.markdown('<div class="page-title">AI 分析</div>', unsafe_allow_html=True)
    st.caption(
        f"检查类型：{wf.get('exam_type', '')} ｜ 检查部位：{wf.get('exam_body_part', '')} ｜ "
        f"检查号：{wf.get('exam_no', '')} ｜ 以影像模型分析为主，描述文本为辅"
    )
    st.markdown("<div class='status-center'>图像 AI 分析中...</div>", unsafe_allow_html=True)

    if wf.get("analysis_running") or not wf.get("ai_result"):
        result = _run_analysis(wf)
        wf.update(result)
        wf["analysis_running"] = False
        st.session_state.workflow = wf

        update_record(
            wf["record_id"],
            {
                "ai_diagnosis": json.dumps(result["ai_result"], ensure_ascii=False),
                "analysis_result": result["analysis_result"],
                "diagnosis_suggestion": result["diagnosis_suggestion"],
                "analysis_duration_sec": result.get("analysis_duration_sec"),
                "workflow_step": "ai_analysis",
            },
        )
        go_to("diagnosis_suggestion")
    else:
        st.info("分析已完成")
        if st.button("查看诊断建议", use_container_width=True):
            go_to("diagnosis_suggestion")
