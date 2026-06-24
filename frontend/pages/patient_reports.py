import streamlit as st

from database.db import list_records_by_account, search_records
from frontend.components.layout import go_to
from frontend.components.report_search import render_report_search


def render():
    st.markdown('<div class="page-title">报告查询</div>', unsafe_allow_html=True)
    st.caption("查询您已审核完成的诊断报告，支持按姓名、检查号搜索")

    account = st.session_state.get("username", "")
    name_q, exam_q = render_report_search("patient_reports")

    if name_q or exam_q:
        records = search_records(patient_name=name_q, exam_no=exam_q)
        records = [r for r in records if r.get("patient_account") == account and r.get("doctor_reviewed")]
    else:
        records = list_records_by_account(account, reviewed=True)

    if not records:
        st.info("暂无已完成的报告。请等待医生完成审核，或在患者信息录入时绑定您的账号（patient）。")
        return

    for rec in records:
        label = (
            f"{rec.get('patient_name', '')} ｜ {rec.get('exam_type', '检查')} ｜ "
            f"检查号:{rec.get('exam_no') or '—'} ｜ "
            f"{rec.get('doctor_verified', '已审核')} ｜ {rec.get('created_at', '')}"
        )
        if st.button(label, key=f"pr_{rec['id']}", use_container_width=True):
            st.session_state.view_record_id = rec["id"]
            st.session_state.current_page = "patient_report_view"
            from frontend.session_auth import save_auth_snapshot

            save_auth_snapshot()
            st.rerun()
