import streamlit as st

from database.db import (
    delete_record,
    get_record,
    is_record_complete,
    list_archive_records,
    list_completed_records,
    list_records_by_account,
    save_report,
)
from frontend.components.layout import go_to
from frontend.components.report_search import filter_records_by_search, render_report_search
from frontend.components.report_doc import (
    build_report_plaintext,
    generate_pdf_bytes,
    pdf_filename,
    render_report_html,
    trigger_print_preview,
)
from frontend.session import default_workflow


def render():
    view_id = st.session_state.get("storage_view_id")
    if view_id:
        _render_detail(view_id)
    else:
        _render_list()


def _render_list():
    st.markdown('<div class="page-title">结果存储</div>', unsafe_allow_html=True)
    st.caption("仅展示已完成全部 6 个流程步骤的病历")

    name_q, exam_q = render_report_search("storage")
    records = filter_records_by_search(list_completed_records(), name_q, exam_q, completed_only=True)
    all_records = list_archive_records()
    incomplete = [r for r in all_records if not is_record_complete(r)]

    if incomplete:
        st.info(f"另有 {len(incomplete)} 条未完成病历保存在「患者档案」中")

    if not records:
        st.warning("暂无已完成全流程的病历")
        if st.button("前往患者档案", use_container_width=True):
            go_to("patient_archive")
        return

    for rec in records:
        label = (
            f"**{rec.get('patient_name', '未知')}** ｜ "
            f"{rec.get('gender', '')} ｜ {rec.get('patient_age', '')}岁 ｜ "
            f"检查号:{rec.get('exam_no') or '—'} ｜ "
            f"{rec.get('exam_type', '未指定')} ｜ ✅ 全流程完成 ｜ {rec.get('created_at', '')}"
        )
        if st.button(label, key=f"rec_{rec['id']}", use_container_width=True):
            st.session_state.storage_view_id = rec["id"]
            st.session_state.view_record_id = rec["id"]
            st.rerun()


def _render_detail(record_id: int):
    record = get_record(record_id)
    if not record:
        st.error("记录不存在")
        if st.button("返回结果存储", use_container_width=True):
            st.session_state.storage_view_id = None
            st.rerun()
        return

    st.markdown('<div class="page-title">结果存储 - 诊断报告</div>', unsafe_allow_html=True)

    if not record.get("report_content"):
        save_report(record_id, build_report_plaintext(record))

    st.markdown(render_report_html(record), unsafe_allow_html=True)

    pdf_bytes = generate_pdf_bytes(record)
    st.markdown('<div class="report-action-marker"></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            label="导出 PDF",
            data=pdf_bytes,
            file_name=pdf_filename(record, record_id),
            mime="application/pdf",
            type="primary",
            key=f"storage_pdf_{record_id}",
            use_container_width=True,
        )
    with c2:
        if st.button("打印报告", key=f"storage_print_{record_id}", use_container_width=True):
            st.session_state[f"storage_do_print_{record_id}"] = True
    if st.session_state.pop(f"storage_do_print_{record_id}", False):
        trigger_print_preview(record)

    if st.button("返回结果存储列表", use_container_width=True):
        st.session_state.storage_view_id = None
        st.rerun()

    st.divider()
    st.markdown("##### 病历管理")
    if st.session_state.get("confirm_delete_id") == record_id:
        account = (record.get("patient_account") or "").strip()
        related_count = len(list_records_by_account(account)) if account else 1
        warn = f"确认删除患者 **{record.get('patient_name', '')}** 的病历？此操作不可恢复。"
        if account and related_count > 1:
            warn += f" 将同时删除账户「{account}」下的 **{related_count}** 条档案。"
        st.warning(warn)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("确认删除", type="primary", key="storage_del_yes", use_container_width=True):
                if delete_record(record_id):
                    st.session_state.confirm_delete_id = None
                    st.session_state.storage_view_id = None
                    st.session_state.view_record_id = None
                    st.session_state.workflow = default_workflow()
                    st.success("病历已删除")
                    st.rerun()
        with c2:
            if st.button("取消", key="storage_del_no", use_container_width=True):
                st.session_state.confirm_delete_id = None
                st.rerun()
    else:
        if st.button("删除档案", type="secondary", use_container_width=True):
            st.session_state.confirm_delete_id = record_id
            st.rerun()
