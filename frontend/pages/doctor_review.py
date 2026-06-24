import streamlit as st

from database.db import (
    get_record,
    list_pending_reviews,
    load_patient_into_workflow,
    parse_ai_diagnosis,
    save_doctor_feedback,
    update_record,
)
from frontend.components.layout import go_to


def render():
    st.markdown('<div class="page-title">医生审核</div>', unsafe_allow_html=True)

    pending = list_pending_reviews()
    wf = st.session_state.workflow
    record_id = wf.get("record_id")

    current = None
    if record_id:
        current = get_record(record_id)
        if current and not (current.get("diagnosis_suggestion") and not current.get("doctor_reviewed")):
            current = None

    if not pending and not current:
        st.markdown("<div class='status-center'>暂无待审核病历</div>", unsafe_allow_html=True)
        return

    target = current if current else pending[0]
    if len(pending) > 1 and not current:
        ids = [f"{r['patient_name']} ({r['id']})" for r in pending]
        pick = st.selectbox("选择待审核病历", ids)
        idx = ids.index(pick)
        target = pending[idx]

    st.session_state.workflow = load_patient_into_workflow(target)
    wf = st.session_state.workflow
    ai = parse_ai_diagnosis(target.get("ai_diagnosis"))
    ai_pred = ai.get("top_prediction", "")

    with st.form("review_form"):
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        st.text_input("患者", value=target.get("patient_name", ""), disabled=True)
        c1, c2 = st.columns(2)
        with c1:
            st.text_input("检查号", value=target.get("exam_no", ""), disabled=True)
        with c2:
            st.text_input("检查类型", value=target.get("exam_type", ""), disabled=True)
        st.text_area("AI 治疗建议", value=target.get("diagnosis_suggestion", ""), height=120, disabled=True)
        doctor_verified = st.text_input(
            "医生确认诊断 *",
            value=ai_pred or "",
        )
        doctor_notes = st.text_area("审核意见", height=100, placeholder="请填写审核意见，无则填「暂无」")
        agree_ai = st.checkbox("AI 诊断与本人判断一致", value=doctor_verified.strip() == ai_pred)
        st.markdown("</div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("完成审核", type="primary", use_container_width=True)

    if submitted:
        if not doctor_verified.strip():
            st.error("请填写医生确认诊断")
            return
        notes = doctor_notes.strip() or "暂无"
        rid = target["id"]
        update_record(
            rid,
            {
                "doctor_reviewed": 1,
                "doctor_verified": doctor_verified.strip(),
                "doctor_notes": notes,
                "workflow_step": "report_generation",
            },
        )
        save_doctor_feedback(
            rid,
            ai_prediction=ai_pred,
            doctor_verified=doctor_verified.strip(),
            agreed=agree_ai or doctor_verified.strip() == ai_pred,
            exam_type=target.get("exam_type", ""),
            analysis_duration_sec=target.get("analysis_duration_sec"),
        )
        try:
            from scripts.iterative_learn import apply_doctor_correction

            iter_result = apply_doctor_correction(rid)
            if iter_result.get("ok") and not iter_result.get("agreed"):
                from scripts.learn_knowledge import learn_knowledge
                from scripts.learn_cases import learn_cases

                learn_knowledge()
                learn_cases()
        except Exception:
            pass
        wf.update(
            {
                "record_id": rid,
                "doctor_reviewed": True,
                "doctor_verified": doctor_verified.strip(),
                "doctor_notes": notes,
            }
        )
        st.session_state.workflow = wf
        st.session_state.view_record_id = None
        st.success("审核完成，反馈已记录；如有纠正将自动纳入知识库与案例库迭代")
        go_to("report_generation")
