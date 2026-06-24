import streamlit as st


def render():
    st.markdown('<div class="page-title">患者首页</div>', unsafe_allow_html=True)
    name = st.session_state.get("display_name", "患者")
    st.markdown(
        f"""
        <div class="form-card">
            <h3>欢迎，{name}</h3>
            <p>您可以使用本系统查询已完成的诊断报告，或查看正在等待医生审核的报告。</p>
            <p class="disclaimer">⚠️ 本系统仅为课程设计模拟，最终诊断结果以医生意见为准。</p>
            <br>
            <p><b>可用功能：</b></p>
            <ul>
                <li><b>报告查询</b>：查看医生已审核完成的诊断报告</li>
                <li><b>正在审核的报告</b>：查看尚未完成医生审核的记录</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
