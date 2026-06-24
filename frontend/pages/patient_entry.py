import streamlit as st

from database.db import create_patient_record, list_records_by_account, update_record
from frontend.components.account_picker import render_account_picker
from frontend.components.layout import go_to

GENDER_OPTIONS = ["请选择", "男", "女", "其他"]


def render():
    # 从其他页面进入时清空表单；提交跳转时不清空（避免 form key 变化导致提交失效）
    if st.session_state.get("_prev_page") != "patient_entry":
        st.session_state.needs_form_clear = True
    st.session_state._prev_page = "patient_entry"

    just_submitted = st.session_state.pop("_patient_entry_submitting", False)
    if st.session_state.get("needs_form_clear") and not just_submitted:
        st.session_state.patient_form_key = st.session_state.get("patient_form_key", 0) + 1
        st.session_state.needs_form_clear = False

    form_key = f"patient_form_{st.session_state.patient_form_key}"
    st.markdown('<div class="page-title">患者信息录入</div>', unsafe_allow_html=True)

    account = render_account_picker("entry", auto_load_record=False)
    if account:
        existing = list_records_by_account(account)
        if existing:
            st.caption(f"该账户已有 {len(existing)} 条病历，本次录入将新建一条")

    with st.form(form_key):
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("患者姓名 *", value="", placeholder="姓名")
            gender = st.selectbox("性别", GENDER_OPTIONS, index=0)
        with col2:
            age = st.text_input("年龄", value="", placeholder="年龄")

        symptoms = st.text_area("症状描述", value="", height=100, placeholder="")
        preliminary = st.text_area("初步判断", value="", height=80, placeholder="")
        st.markdown("</div>", unsafe_allow_html=True)

        btn_col1, btn_col2, _ = st.columns([1, 1, 4])
        with btn_col1:
            cancel = st.form_submit_button("取消", use_container_width=True)
        with btn_col2:
            submit = st.form_submit_button("录入", type="primary", use_container_width=True)

    if cancel:
        go_to("home")
        return

    if submit:
        if not account:
            st.session_state.needs_form_clear = False
            st.error("请先在上方选择患者账户")
            return
        if not name.strip():
            st.session_state.needs_form_clear = False
            st.error("请填写患者姓名")
            return
        if gender == "请选择":
            st.session_state.needs_form_clear = False
            st.error("请选择性别")
            return
        if not age.strip():
            st.session_state.needs_form_clear = False
            st.error("请填写年龄")
            return
        try:
            age_val = int(age.strip())
            if age_val < 0 or age_val > 120:
                raise ValueError
        except ValueError:
            st.session_state.needs_form_clear = False
            st.error("年龄须为 0-120 的整数")
            return

        record_id = create_patient_record(
            {
                "patient_name": name.strip(),
                "gender": gender,
                "patient_age": age_val,
                "symptoms": symptoms,
                "preliminary_diagnosis": preliminary,
                "patient_account": account,
            }
        )
        wf = st.session_state.workflow
        wf.update(
            {
                "record_id": record_id,
                "patient_name": name.strip(),
                "gender": gender,
                "patient_age": age_val,
                "symptoms": symptoms,
                "preliminary_diagnosis": preliminary,
                "patient_account": account,
            }
        )
        st.session_state.workflow = wf
        st.session_state.view_record_id = None
        update_record(record_id, {"workflow_step": "image_upload"})
        st.session_state._patient_entry_submitting = True
        st.session_state.needs_form_clear = False
        st.success("患者信息已存入患者档案，正在进入影像上传…")
        go_to("image_upload")
        return
