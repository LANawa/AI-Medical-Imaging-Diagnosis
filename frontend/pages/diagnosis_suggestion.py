import streamlit as st

from database.db import update_record
from frontend.components.layout import go_to


def render():
    wf = st.session_state.workflow
    if not wf.get("record_id") or not wf.get("analysis_result"):
        st.warning("请先完成 AI 分析")
        if st.button("前往 AI 分析", use_container_width=True):
            go_to("ai_analysis")
        return

    st.markdown('<div class="page-title">诊断建议生成</div>', unsafe_allow_html=True)

    with st.form("suggestion_form"):
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.text_input("患者姓名", value=wf.get("patient_name", ""), disabled=True)
            st.text_input("性别", value=wf.get("gender", ""), disabled=True)
        with col2:
            st.number_input("年龄", value=int(wf.get("patient_age", 0)), disabled=True)
            st.text_input("检查类型", value=wf.get("exam_type", ""), disabled=True)

        st.text_area("症状", value=wf.get("symptoms", ""), disabled=True, height=80)
        st.text_area("初步判断", value=wf.get("preliminary_diagnosis", ""), disabled=True, height=60)

        st.text_area(
            "分析结果",
            value=wf.get("analysis_result", ""),
            height=140,
            disabled=True,
            help="由 AI 结合程序自动填入",
        )

        suggestion = st.text_area(
            "诊断建议",
            value=wf.get("diagnosis_suggestion", ""),
            height=200,
            help="可在此修改 AI 生成的诊断建议",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if st.form_submit_button("保存", type="primary", use_container_width=True):
            wf["diagnosis_suggestion"] = suggestion
            st.session_state.workflow = wf
            update_record(
                wf["record_id"],
                {
                    "diagnosis_suggestion": suggestion,
                    "workflow_step": "doctor_review",
                },
            )
            st.success("诊断建议已保存")
            go_to("doctor_review")
