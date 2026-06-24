import streamlit as st

from database.db import get_record, parse_json_field, resolve_lesion_info, search_clinical_cases
from frontend.components.layout import go_to
from knowledge.case_builder import build_case_lesion_info, display_keywords, normalize_case
from knowledge.exam_config import EXAM_TYPES
from knowledge.text_localize import localize_case_description
from nlp.text_preprocess import format_lesion_text


def _case_lesion_info(case: dict) -> dict:
    """优先从来源病历读取病变信息，与结果存储报告一致。"""
    source_id = case.get("source_record_id")
    if source_id:
        record = get_record(int(source_id))
        if record:
            return resolve_lesion_info(record)
    stored = parse_json_field(case.get("lesion_info")) or {}
    if stored:
        return stored
    return {}


def render():
    st.markdown('<div class="page-title">典型案例库</div>', unsafe_allow_html=True)
    st.caption("与「结果存储」同步：报告完成后自动入库；在结果存储删除档案后，对应案例一并移除")

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        keyword = st.text_input("关键词", placeholder="描述/诊断/关键词")
    with c2:
        exam_type = st.selectbox("检查类型", ["全部"] + EXAM_TYPES)
    with c3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        do_search = st.button("检索", type="primary", use_container_width=True)

    diagnosis_q = st.text_input("诊断病种", placeholder="可选，如：肺炎")

    if do_search or keyword or diagnosis_q:
        cases = search_clinical_cases(
            keyword=keyword,
            exam_type="" if exam_type == "全部" else exam_type,
            diagnosis=diagnosis_q,
            limit=200,
        )
    else:
        cases = search_clinical_cases(limit=200)

    # 过滤低质量案例（文件名占位描述等）
    filtered = []
    for case in cases:
        c = {
            "exam_type": case.get("exam_type", ""),
            "diagnosis": case.get("diagnosis", ""),
            "description": case.get("description", ""),
            "exam_body_part": case.get("exam_body_part", ""),
            "keywords": parse_json_field(case.get("keywords")) or [],
        }
        if normalize_case(c):
            filtered.append(case)
    cases = filtered

    if not cases:
        st.info("暂无典型案例。完成全流程并生成报告后，病例将自动入库。")
        if st.button("前往患者档案", use_container_width=True):
            go_to("patient_archive")
        return

    st.caption(f"共 {len(cases)} 条案例")
    for case in cases:
        label = (
            f"{case.get('diagnosis', '未知')} ｜ {case.get('exam_type', '')} ｜ "
            f"{case.get('exam_body_part', '')} ｜ {case.get('created_at', '')}"
        )
        with st.expander(label):
            st.markdown("**影像描述**")
            desc_cn = localize_case_description(
                case.get("description", "") or "",
                case.get("diagnosis", "") or "",
                case.get("exam_type", "") or "",
            )
            st.write(desc_cn or "（无）")
            kw = display_keywords(case)
            if kw:
                st.caption(f"关键词：{', '.join(kw)}")
            lesion = _case_lesion_info(case)
            if not lesion or lesion.get("locations") == ["未明确"]:
                lesion = build_case_lesion_info(
                    case.get("exam_type", ""),
                    case.get("diagnosis", ""),
                    case.get("description", ""),
                    case.get("exam_body_part", ""),
                )
            st.markdown("**病变识别**")
            st.text(format_lesion_text(lesion))
            if case.get("source_record_id"):
                st.caption(f"来源病历 ID：{case['source_record_id']}（请在结果存储中管理删除）")
