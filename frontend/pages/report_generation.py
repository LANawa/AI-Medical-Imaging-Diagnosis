import streamlit as st

from database.db import get_record, save_report
from frontend.components.account_picker import render_account_picker
from frontend.components.layout import go_to
from frontend.components.report_doc import (
    build_report_plaintext,
    generate_pdf_bytes,
    pdf_filename,
    render_report_html,
    trigger_print_preview,
)


def _resolve_report_record_id(wf: dict) -> int | None:
    """当前流程待生成报告优先于历史浏览留下的 view_record_id。"""
    wf_rid = wf.get("record_id")
    view_rid = st.session_state.get("view_record_id")

    if wf_rid:
        rec = get_record(wf_rid)
        if rec and rec.get("doctor_reviewed") and not rec.get("report_content"):
            if view_rid and view_rid != wf_rid:
                st.session_state.view_record_id = None
            return wf_rid

    if view_rid:
        return view_rid
    return wf_rid


def _ensure_report_saved(record_id: int, record: dict) -> None:
    if not record.get("report_content"):
        save_report(record_id, build_report_plaintext(record))


def _render_report_actions(record: dict, record_id: int, key_prefix: str, show_nav: bool = True) -> None:
    st.markdown(render_report_html(record), unsafe_allow_html=True)

    pdf_bytes = generate_pdf_bytes(record)
    st.markdown('<div class="report-action-marker"></div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.download_button(
            label="导出 PDF",
            data=pdf_bytes,
            file_name=pdf_filename(record, record_id),
            mime="application/pdf",
            type="primary",
            key=f"{key_prefix}_pdf_{record_id}",
            use_container_width=True,
        )
    with c2:
        if st.button("打印报告", key=f"{key_prefix}_print_{record_id}", use_container_width=True):
            st.session_state[f"{key_prefix}_do_print_{record_id}"] = True
    with c3:
        if show_nav and st.button("前往结果存储", key=f"{key_prefix}_storage_{record_id}", use_container_width=True):
            go_to("result_storage")
    with c4:
        if show_nav and st.button("返回首页", key=f"{key_prefix}_home_{record_id}", use_container_width=True):
            go_to("home")

    if st.session_state.pop(f"{key_prefix}_do_print_{record_id}", False):
        trigger_print_preview(record)


def render():
    st.markdown('<div class="page-title">报告生成</div>', unsafe_allow_html=True)

    if st.session_state.get("user_role") == "doctor":
        render_account_picker("report", auto_load_record=True)

    wf = st.session_state.workflow
    view_id = _resolve_report_record_id(wf)

    if not view_id:
        st.info("请先在上方选择患者账户载入病历，或从流程上一步进入")
        return

    record = get_record(view_id)
    if not record:
        st.error("记录不存在")
        return

    if not record.get("doctor_reviewed"):
        st.warning("医生尚未完成审核，无法生成正式报告")
        if st.button("前往医生审核", use_container_width=True):
            st.session_state.workflow["record_id"] = view_id
            go_to("doctor_review")
        return

    _ensure_report_saved(view_id, record)
    record = get_record(view_id) or record
    is_doctor = st.session_state.get("user_role") == "doctor"
    _render_report_actions(record, view_id, "report_gen", show_nav=is_doctor)

    if not is_doctor:
        if st.button("返回报告查询", use_container_width=True):
            go_to("patient_reports")
