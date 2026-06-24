"""报告/档案搜索：按患者姓名、检查号"""
import streamlit as st

from database.db import search_records


def render_report_search(key_prefix: str, completed_only: bool = False) -> tuple[str, str]:
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        name_q = st.text_input(
            "患者姓名",
            value=st.session_state.get(f"{key_prefix}_search_name", ""),
            placeholder="输入患者姓名",
            key=f"{key_prefix}_name_input",
        )
    with c2:
        exam_q = st.text_input(
            "检查号",
            value=st.session_state.get(f"{key_prefix}_search_exam", ""),
            placeholder="输入检查号",
            key=f"{key_prefix}_exam_input",
        )
    with c3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        do_search = st.button("搜索", key=f"{key_prefix}_search_btn", use_container_width=True)

    if do_search:
        st.session_state[f"{key_prefix}_search_name"] = name_q
        st.session_state[f"{key_prefix}_search_exam"] = exam_q
        st.session_state[f"{key_prefix}_search_active"] = True

    if st.session_state.get(f"{key_prefix}_search_active") and (name_q or exam_q):
        return name_q, exam_q
    if st.session_state.get(f"{key_prefix}_search_active"):
        return st.session_state.get(f"{key_prefix}_search_name", ""), st.session_state.get(
            f"{key_prefix}_search_exam", ""
        )
    return "", ""


def filter_records_by_search(records: list, name_q: str, exam_q: str, completed_only: bool = False) -> list:
    if not name_q and not exam_q:
        return records
    return search_records(patient_name=name_q, exam_no=exam_q, completed_only=completed_only)
