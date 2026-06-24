import streamlit as st

from database.db import list_records_by_account


def render():
    st.markdown('<div class="page-title">正在审核的报告</div>', unsafe_allow_html=True)
    st.caption("以下报告医生尚未审核完成，请耐心等待")

    account = st.session_state.get("username", "")
    records = list_records_by_account(account, reviewed=False)

    if not records:
        st.info("暂无待审核报告")
        return

    for rec in records:
        step = rec.get("workflow_step", "进行中")
        st.markdown(
            f"""
            <div class="form-card">
                <b>检查类型</b>：{rec.get('exam_type') or '待上传'}<br>
                <b>当前阶段</b>：{step}<br>
                <b>提交时间</b>：{rec.get('created_at', '')}<br>
                <b>状态</b>：⏳ 医生尚未审核完成，请耐心等待
            </div>
            """,
            unsafe_allow_html=True,
        )
