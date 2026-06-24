import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from database.db import UPLOAD_DIR, generate_exam_no, update_record
from frontend.components.account_picker import render_account_picker
from frontend.components.layout import go_to
from knowledge.exam_config import EXAM_TYPES, get_body_parts
from nlp.text_preprocess import preprocess_description

def _sync_exam_type() -> None:
    """检查类型变更时，同步 workflow 并重置不匹配的检查部位。"""
    new_type = st.session_state.upload_exam_type
    wf = st.session_state.workflow
    parts = get_body_parts(new_type)
    wf["exam_type"] = new_type
    if wf.get("exam_body_part") not in parts:
        wf["exam_body_part"] = parts[0]
    st.session_state.workflow = wf


def _save_uploaded_image(uploaded, record_id: str) -> tuple[str, str]:
    """保存上传图片；WebP 等格式统一转为 PNG，便于预览与 API 分析。"""
    raw = uploaded.getvalue()
    if not raw:
        raise ValueError("上传文件为空")
    try:
        img = Image.open(BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"无法识别图片格式，请上传 PNG/JPG/BMP/WebP：{exc}") from exc
    stem = Path(uploaded.name).stem or "image"
    save_path = UPLOAD_DIR / f"{record_id}_{stem}.png"
    img.save(save_path, format="PNG", optimize=True)
    return str(save_path), f"{stem}.png"


def render():
    wf = st.session_state.workflow
    st.markdown('<div class="page-title">影像描述上传</div>', unsafe_allow_html=True)

    render_account_picker("upload", auto_load_record=True)
    wf = st.session_state.workflow

    if not wf.get("record_id"):
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        st.info("请先完成患者信息录入，或从患者档案载入已有病历后再上传影像。")
        if st.button("前往患者信息录入", type="primary", use_container_width=True):
            go_to("patient_entry")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    if wf.get("patient_name"):
        st.caption(f"当前患者：{wf.get('patient_name', '')}")

    exam_type_default = wf.get("exam_type", "胸部CT")
    if exam_type_default not in EXAM_TYPES:
        exam_type_default = EXAM_TYPES[0]
    record_id = wf["record_id"]
    if (
        "upload_exam_type" not in st.session_state
        or st.session_state.get("_upload_sync_record") != record_id
    ):
        st.session_state.upload_exam_type = exam_type_default
        st.session_state._upload_sync_record = record_id

    upload_type = st.session_state.upload_exam_type
    type_index = EXAM_TYPES.index(upload_type) if upload_type in EXAM_TYPES else 0

    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox(
            "检查类型",
            EXAM_TYPES,
            index=type_index,
            key="upload_exam_type",
            on_change=_sync_exam_type,
        )
        exam_type = st.session_state.upload_exam_type
        body_part_options = get_body_parts(exam_type)
        default_part = wf.get("exam_body_part", body_part_options[0])
        if default_part not in body_part_options:
            default_part = body_part_options[0]
        exam_body_part = st.selectbox(
            "检查部位",
            body_part_options,
            index=body_part_options.index(default_part),
            key=f"upload_body_part_{exam_type}",
            help="脊柱病变请选「脊柱」，系统将进行临床推理（如溶骨性转移瘤 vs 压缩性骨折）",
        )
    with col2:
        exam_no = st.text_input(
            "检查号",
            value=wf.get("exam_no") or generate_exam_no(),
            help="系统自动生成，可手动修改",
        )
        exam_time = st.date_input(
            "检查时间",
            value=datetime.strptime(wf["exam_time"], "%Y-%m-%d").date()
            if wf.get("exam_time") and len(str(wf.get("exam_time"))) >= 10
            else datetime.now().date(),
        )

    uploaded = st.file_uploader(
        "影像录入",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
        help="支持 PNG / JPG / BMP / WebP；WebP 上传后自动转为 PNG 再分析",
    )
    description = st.text_area(
        "影像描述文本（可选，供医生审核参考，不参与 AI 分析）",
        value=wf.get("description", ""),
        height=160,
        placeholder="请输入或粘贴影像描述，如：右肺上叶可见类圆形高密度影... / Right upper lobe nodule...",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    btn_col1, btn_col2, _ = st.columns([1, 1, 4])
    with btn_col1:
        cancel = st.button("取消", use_container_width=True)
    with btn_col2:
        submit = st.button("提交", type="primary", use_container_width=True)

    if wf.get("image_path") and Path(wf["image_path"]).exists():
        st.image(wf["image_path"], caption="已上传影像", width=300)

    if cancel:
        go_to("patient_archive")

    if submit:
        if not wf.get("record_id"):
            st.error("请先在上方选择患者账户并载入病历，或完成患者信息录入")
            return
        if not uploaded and not wf.get("image_path"):
            st.error("请上传影像图片（本系统仅支持图像 AI 分析）")
            return

        desc_text = description.strip()
        prep = preprocess_description(desc_text) if desc_text else {
            "language": "zh", "keywords": [], "lesion_info": {},
        }
        image_path = wf.get("image_path", "")
        image_name = wf.get("image_name", "")
        if uploaded:
            try:
                image_path, image_name = _save_uploaded_image(uploaded, wf["record_id"])
            except ValueError as exc:
                st.error(str(exc))
                return

        exam_time_str = exam_time.strftime("%Y-%m-%d")
        wf.update(
            {
                "exam_type": exam_type,
                "exam_no": exam_no.strip(),
                "exam_body_part": exam_body_part,
                "exam_time": exam_time_str,
                "description": desc_text,
                "description_lang": prep["language"],
                "keywords": prep["keywords"],
                "lesion_info": prep["lesion_info"],
                "image_path": image_path,
                "image_name": image_name,
                "analysis_running": True,
            }
        )
        st.session_state.workflow = wf

        update_record(
            wf["record_id"],
            {
                "exam_type": exam_type,
                "exam_no": exam_no.strip(),
                "exam_body_part": exam_body_part,
                "exam_time": exam_time_str,
                "description": desc_text,
                "description_lang": prep["language"],
                "keywords": json.dumps(prep["keywords"], ensure_ascii=False),
                "lesion_info": json.dumps(prep["lesion_info"], ensure_ascii=False),
                "image_path": image_path,
                "workflow_step": "image_upload",
            },
        )
        lang_label = "英文" if prep["language"] == "en" else "中文"
        st.caption(f"已识别语言：{lang_label} ｜ 关键词：{', '.join(prep['keywords'][:5]) or '无'}")
        go_to("ai_analysis")
