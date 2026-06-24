import streamlit as st

from database.db import get_record, load_patient_into_workflow
from frontend.components.layout import go_to


def render():
    st.markdown('<div class="page-title">选择患者</div>', unsafe_allow_html=True)
    st.caption("从已录入的患者中选择，选择后将返回影像描述上传页面")

    from database.db import list_patient_profiles

    patients = list_patient_profiles()
    if not patients:
        st.info("暂无已录入患者，请先完成患者信息录入")
        if st.button("前往患者信息录入", use_container_width=True):
            go_to("patient_entry", patient_entry_source="fresh")
        return

    for p in patients:
        label = (
            f"{p.get('patient_name', '未知')} ｜ {p.get('gender', '')} ｜ "
            f"{p.get('patient_age', '')}岁 ｜ 账号:{p.get('patient_account') or '未绑定'}"
        )
        if st.button(label, key=f"sel_{p['id']}", use_container_width=True):
            record = get_record(p["id"])
            if record:
                wf = st.session_state.workflow
                loaded = load_patient_into_workflow(record)
                wf.update(loaded)
                st.session_state.workflow = wf
                st.success(f"已选择患者：{record['patient_name']}")
                go_to("image_upload")

    if st.button("返回影像描述上传", use_container_width=True):
        go_to("image_upload")
