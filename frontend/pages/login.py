import streamlit as st

from frontend.auth import verify_login


def render():
    st.markdown(
        """
        <div class="login-card">
            <h2 style="text-align:center;color:#1a3a5c;margin-bottom:8px;">AI医学影像辅助诊断系统</h2>
            <p style="text-align:center;color:#64748b;margin-bottom:24px;">请登录后使用</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("用户名", placeholder="请输入用户名")
            password = st.text_input("密码", type="password", placeholder="请输入密码")
            submit = st.form_submit_button("登录", type="primary", use_container_width=True)

        if submit:
            user = verify_login(username, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.username = user["username"]
                st.session_state.user_role = user["role"]
                st.session_state.display_name = user["display_name"]
                if user["role"] == "doctor":
                    st.session_state.current_page = "home"
                else:
                    st.session_state.current_page = "patient_home"
                from frontend.session_auth import save_auth_snapshot, sync_auth_to_browser

                save_auth_snapshot()
                sync_auth_to_browser()
                st.rerun()
            else:
                st.error("用户名或密码错误")

        st.caption("医生账号：doctor / 123456 ｜ 患者账号：patient / 123456")
        st.caption("⚠️ 本系统仅为课程设计模拟，不能替代专业医生的诊断")
