import html

import streamlit as st

from database.db import (
    delete_record,
    get_record,
    get_progress_label,
    infer_workflow_step,
    is_record_complete,
    list_archive_records,
    list_records_by_account,
    load_patient_into_workflow,
    parse_ai_diagnosis,
    update_patient_profile,
)
from frontend.components.layout import go_to
from frontend.components.report_doc import render_report_html
from frontend.components.report_search import filter_records_by_search, render_report_search
from frontend.session import default_workflow

GENDER_OPTIONS = ["男", "女", "其他"]


def _sync_workflow_from_record(record: dict) -> None:
    wf = st.session_state.workflow
    if wf.get("record_id") != record.get("id"):
        return
    wf.update(
        {
            "patient_name": record.get("patient_name", ""),
            "gender": record.get("gender", ""),
            "patient_age": record.get("patient_age", 0),
            "symptoms": record.get("symptoms", ""),
            "preliminary_diagnosis": record.get("preliminary_diagnosis", ""),
            "doctor_verified": record.get("doctor_verified", ""),
        }
    )
    st.session_state.workflow = wf


def render():
    view_id = st.session_state.get("archive_view_id")
    if view_id:
        _render_detail(view_id)
    else:
        _render_list()


def _render_list():
    st.markdown('<div class="page-title">患者档案</div>', unsafe_allow_html=True)
    st.caption("所有已录入患者病历；中途退出也会保存，并记录当前进度")

    name_q, exam_q = render_report_search("archive")
    records = filter_records_by_search(list_archive_records(), name_q, exam_q)
    if not records:
        st.info("暂无患者档案，请前往「患者信息录入」添加")
        if st.button("前往患者信息录入", use_container_width=True):
            go_to("patient_entry")
        return

    for rec in records:
        progress = get_progress_label(rec)
        complete_tag = "✅ 已完结" if is_record_complete(rec) else f"⏳ {progress}"
        label = (
            f"{rec.get('patient_name', '未知')} ｜ {rec.get('gender', '')} ｜ "
            f"{rec.get('patient_age', '')}岁 ｜ 检查号:{rec.get('exam_no') or '—'} ｜ "
            f"账户:{rec.get('patient_account') or '未绑定'} ｜ "
            f"{complete_tag} ｜ {rec.get('created_at', '')}"
        )
        if st.button(label, key=f"arch_{rec['id']}", use_container_width=True):
            st.session_state.archive_view_id = rec["id"]
            st.rerun()


def _render_detail(record_id: int):
    record = get_record(record_id)
    if not record:
        st.error("记录不存在")
        if st.button("返回患者档案", use_container_width=True):
            st.session_state.archive_view_id = None
            st.rerun()
        return

    st.markdown('<div class="page-title">患者档案</div>', unsafe_allow_html=True)
    progress = get_progress_label(record)
    st.markdown(f'<div class="archive-progress">当前进度：{html.escape(progress)}</div>', unsafe_allow_html=True)

    st.markdown(render_report_html(record), unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("返回患者档案列表", use_container_width=True):
            st.session_state.archive_view_id = None
            st.rerun()
    with col2:
        if not is_record_complete(record):
            if st.button("继续该病历流程", use_container_width=True):
                st.session_state.workflow = load_patient_into_workflow(record)
                st.session_state.view_record_id = None
                step = infer_workflow_step(record)
                page_map = {
                    "patient_entry": "patient_entry",
                    "image_upload": "image_upload",
                    "ai_analysis": "ai_analysis",
                    "diagnosis_suggestion": "diagnosis_suggestion",
                    "doctor_review": "doctor_review",
                    "report_generation": "report_generation",
                    "completed": "result_storage",
                }
                go_to(page_map.get(step, "image_upload"))
        elif st.button("查看正式报告", use_container_width=True):
            st.session_state.view_record_id = record_id
            go_to("report_generation")

    st.divider()
    st.markdown("##### 权限管理")
    account = (record.get("patient_account") or "").strip()
    related_count = len(list_records_by_account(account)) if account else 1

    if st.session_state.get("archive_edit_id") == record_id:
        _render_edit_form(record)
    elif st.session_state.get("confirm_archive_delete") == record_id:
        msg = f"确认删除患者 **{record.get('patient_name', '')}** 的病历？此操作不可恢复。"
        if account and related_count > 1:
            msg += f" 将同时删除账户「{account}」下的 **{related_count}** 条档案。"
        st.warning(msg)
        c1, c2 = st.columns(2)
        with c1:
            if st.button("确认删除", type="primary", key="archive_del_yes", use_container_width=True):
                related_ids = (
                    {r["id"] for r in list_records_by_account(account)}
                    if account
                    else {record_id}
                )
                if delete_record(record_id, cascade_account=True):
                    wf = st.session_state.workflow
                    if wf.get("record_id") in related_ids or (
                        account and wf.get("patient_account") == account
                    ):
                        st.session_state.workflow = default_workflow()
                    st.session_state.confirm_archive_delete = None
                    st.session_state.archive_view_id = None
                    st.session_state.view_record_id = None
                    st.session_state.confirm_delete_id = None
                    st.session_state.storage_view_id = None
                    st.success("患者档案已删除")
                    st.rerun()
                else:
                    st.error("删除失败，记录可能已不存在")
        with c2:
            if st.button("取消", key="archive_del_no", use_container_width=True):
                st.session_state.confirm_archive_delete = None
                st.rerun()
    else:
        st.markdown('<div class="archive-perm-marker"></div>', unsafe_allow_html=True)
        c_edit, c_del = st.columns(2)
        with c_edit:
            if st.button("修改患者信息", type="secondary", key="archive_edit_btn", use_container_width=True):
                st.session_state.archive_edit_id = record_id
                st.session_state.confirm_archive_delete = None
                st.rerun()
        with c_del:
            if st.button("删除该患者档案", type="primary", key="archive_del_btn", use_container_width=True):
                st.session_state.confirm_archive_delete = record_id
                st.session_state.archive_edit_id = None
                st.rerun()


def _render_edit_form(record: dict) -> None:
    record_id = record["id"]
    ai = parse_ai_diagnosis(record.get("ai_diagnosis"))
    ai_pred = (ai.get("top_prediction") or "").strip()
    reviewed = bool(record.get("doctor_reviewed"))
    gender = record.get("gender") or "男"
    gender_idx = GENDER_OPTIONS.index(gender) if gender in GENDER_OPTIONS else 0

    st.markdown("**修改患者信息**（保存后同步更新结果存储、典型案例库与统计分析）")
    with st.form(f"archive_edit_{record_id}"):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("患者姓名 *", value=record.get("patient_name", ""))
            gender_sel = st.selectbox("性别", GENDER_OPTIONS, index=gender_idx)
        with col2:
            age = st.text_input("年龄 *", value=str(record.get("patient_age") or ""))
        symptoms = st.text_area("症状描述", value=record.get("symptoms", "") or "", height=100)
        preliminary = st.text_area("初步判断", value=record.get("preliminary_diagnosis", "") or "", height=80)

        doctor_verified = ""
        agree_ai = False
        if reviewed:
            st.caption(f"AI 主要诊断：{ai_pred or '—'}（仅供参考，不可在此修改）")
            doctor_verified = st.text_input(
                "医生确认诊断",
                value=record.get("doctor_verified", "") or ai_pred,
            )
            current_dv = (record.get("doctor_verified") or "").strip()
            agree_ai = st.checkbox(
                "AI 诊断与本人判断一致",
                value=current_dv == ai_pred if current_dv else True,
            )
        else:
            st.caption("尚未完成医生审核，确诊与 AI 一致性可在审核后修改。")

        btn1, btn2 = st.columns(2)
        with btn1:
            save = st.form_submit_button("保存修改", type="primary", use_container_width=True)
        with btn2:
            cancel = st.form_submit_button("取消", use_container_width=True)

    if cancel:
        st.session_state.archive_edit_id = None
        st.rerun()

    if save:
        if not name.strip():
            st.error("请填写患者姓名")
            return
        if not age.strip():
            st.error("请填写年龄")
            return
        try:
            age_val = int(age.strip())
            if age_val < 0 or age_val > 120:
                raise ValueError
        except ValueError:
            st.error("年龄须为 0-120 的整数")
            return
        if reviewed and not doctor_verified.strip():
            st.error("请填写医生确认诊断")
            return

        ok = update_patient_profile(
            record_id,
            patient_name=name.strip(),
            gender=gender_sel,
            patient_age=age_val,
            symptoms=symptoms.strip(),
            preliminary_diagnosis=preliminary.strip(),
            doctor_verified=doctor_verified.strip() if reviewed else None,
            ai_agreed=agree_ai if reviewed else None,
        )
        if ok:
            updated = get_record(record_id)
            if updated:
                _sync_workflow_from_record(updated)
            st.session_state.archive_edit_id = None
            st.success("患者信息已更新，相关报告与统计已同步")
            st.rerun()
        else:
            st.error("保存失败，记录可能已不存在")
