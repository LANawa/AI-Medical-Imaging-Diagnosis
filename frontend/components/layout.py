import streamlit as st

DOCTOR_PAGES = [
    ("home", "首页"),
    ("patient_entry", "患者信息录入"),
    ("image_upload", "影像描述上传"),
    ("ai_analysis", "AI分析"),
    ("diagnosis_suggestion", "诊断建议生成"),
    ("doctor_review", "医生审核"),
    ("report_generation", "报告生成"),
    ("result_storage", "结果存储"),
    ("case_library", "典型案例库"),
    ("statistics", "统计分析"),
]

PATIENT_PAGES = [
    ("patient_home", "首页"),
    ("patient_reports", "报告查询"),
    ("patient_pending", "正在审核的报告"),
]

CUSTOM_CSS = """
<style>
    header[data-testid="stHeader"] { display: none; }
    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }

    .block-container {
        padding-top: 8px !important;
        padding-bottom: 64px !important;
        max-width: 100% !important;
    }

    /* 统一按钮：文字居中、高度一致、铺满容器 */
    div[data-testid="stButton"],
    div[data-testid="stDownloadButton"],
    div[data-testid="stFormSubmitButton"] {
        width: 100%;
    }

    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button,
    .stFormSubmitButton button {
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
        width: 100% !important;
        min-height: 40px !important;
        height: 40px !important;
        padding: 0 16px !important;
        font-size: 14px !important;
        font-weight: 500 !important;
        line-height: 1 !important;
        border-radius: 6px !important;
        box-sizing: border-box !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .stButton > button [data-testid="stMarkdownContainer"],
    .stDownloadButton > button [data-testid="stMarkdownContainer"],
    .stFormSubmitButton > button [data-testid="stMarkdownContainer"] {
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
    }

    .stButton > button p,
    .stDownloadButton > button p,
    .stFormSubmitButton > button p,
    .stFormSubmitButton button p {
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
        text-align: center !important;
        line-height: 1 !important;
    }

    /* Streamlit 1.58：按钮内文字水平垂直居中 */
    div[data-testid="stButton"] > button > div,
    div[data-testid="stDownloadButton"] > button > div,
    div[data-testid="stFormSubmitButton"] > button > div {
        width: 100% !important;
        height: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }

    div[data-testid="stButton"] > button > div p,
    div[data-testid="stDownloadButton"] > button > div p,
    div[data-testid="stFormSubmitButton"] > button > div p,
    div[data-testid="stButton"] button p,
    div[data-testid="stBaseButton-primary"] p,
    div[data-testid="stBaseButton-secondary"] p {
        margin: 0 !important;
        padding: 0 !important;
        width: 100% !important;
        text-align: center !important;
        line-height: 1.2 !important;
        display: block !important;
    }

    .header-row-marker + div[data-testid="stHorizontalBlock"] {
        margin-bottom: 6px;
        gap: 8px !important;
        align-items: center !important;
    }

    .header-row-marker + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] {
        width: 100%;
    }

    .header-row-marker + div[data-testid="stHorizontalBlock"] .stButton > button,
    .header-row-marker + div[data-testid="stHorizontalBlock"] button[data-testid^="stBaseButton"] {
        width: 100% !important;
        min-height: 40px !important;
        height: 40px !important;
        font-size: 14px !important;
    }

    .header-row-marker + div[data-testid="stHorizontalBlock"] .login-text {
        text-align: left;
        white-space: nowrap;
    }

    .nav-row-marker + div[data-testid="stHorizontalBlock"] {
        background: linear-gradient(135deg, #1a3a5c 0%, #2d6a9f 100%);
        padding: 8px 16px;
        margin: 0 -1rem 12px -1rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.12);
        gap: 8px !important;
        align-items: stretch !important;
    }

    .nav-row-marker + div[data-testid="stHorizontalBlock"] > div {
        min-width: 0;
    }

    .nav-row-marker + div[data-testid="stHorizontalBlock"] div[data-testid="stButton"] {
        width: 100%;
    }

    .nav-row-marker + div[data-testid="stHorizontalBlock"] .stButton > button {
        width: 100% !important;
        min-height: 40px !important;
        height: 40px !important;
        padding: 0 6px !important;
        font-size: 13px !important;
    }

    .login-text {
        color: #64748b;
        font-size: 13px;
        line-height: 40px;
        text-align: right;
        white-space: nowrap;
    }

    .account-picker-row {
        margin: 8px 0 16px 0;
    }

    .content-center {
        max-width: 960px;
        margin: 0 auto;
        padding: 8px 16px 24px;
    }

    .bottom-footer {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        z-index: 999999;
        background: #1a3a5c;
        color: #ffffff;
        text-align: center;
        padding: 12px 0;
        font-size: 15px;
        letter-spacing: 2px;
        box-shadow: 0 -2px 8px rgba(0,0,0,0.1);
    }

    .form-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 28px 32px;
        margin: 16px 0;
    }

    .page-title {
        font-size: 22px;
        font-weight: 600;
        color: #1a3a5c;
        margin-bottom: 20px;
        padding-bottom: 10px;
        border-bottom: 2px solid #2d6a9f;
    }

    .status-center {
        text-align: center;
        padding: 80px 20px;
        font-size: 22px;
        color: #64748b;
    }

    .disclaimer {
        color: #94a3b8;
        font-size: 13px;
        margin-top: 8px;
    }

    .archive-doc {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 36px 60px 48px;
        margin: 16px auto 24px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }

    .archive-header {
        text-align: center;
        font-size: 22px;
        color: #1f2937;
        letter-spacing: 1px;
        margin-bottom: 20px;
        line-height: 1.6;
    }

    .archive-header span {
        font-size: 22px;
        font-weight: 500;
    }

    .archive-header .sep {
        margin: 0 14px;
        color: #9ca3af;
        font-weight: 300;
    }

    .archive-divider {
        border: none;
        border-top: 1px solid #d1d5db;
        margin: 0 0 28px 0;
    }

    .archive-section {
        margin-bottom: 28px;
    }

    .archive-label {
        font-size: 15px;
        color: #374151;
        margin-bottom: 6px;
    }

    .archive-label.bold {
        font-weight: 700;
    }

    .archive-content {
        font-size: 15px;
        color: #4b5563;
        line-height: 1.9;
        text-indent: 2em;
        white-space: pre-wrap;
        min-height: 1.9em;
    }

    .archive-block {
        font-size: 15px;
        color: #4b5563;
        line-height: 1.9;
    }

    .archive-block .report-line,
    .archive-block .report-indent {
        margin: 0 0 6px 0;
        padding: 0;
    }

    .archive-block .report-indent {
        text-indent: 2em;
    }

    .archive-progress {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 12px;
    }

    .report-doc {
        max-width: 100%;
        margin-left: auto;
        margin-right: auto;
    }

    .report-footer {
        margin-top: 32px;
        padding-top: 16px;
        border-top: 1px dashed #e5e7eb;
        font-size: 13px;
        color: #94a3b8;
        text-align: center;
    }

    .report-exam-title {
        text-align: center;
        font-size: 18px;
        font-weight: 600;
        color: #1a3a5c;
        margin-bottom: 8px;
    }

    .report-exam-meta {
        text-align: center;
        font-size: 13px;
        color: #64748b;
        margin-bottom: 20px;
    }

    @media print {
        .bottom-footer, header, footer { display: none !important; }
        .archive-doc { box-shadow: none; border: none; }
    }

    .report-action-marker + div[data-testid="stHorizontalBlock"] {
        margin-top: 16px;
        gap: 12px !important;
        align-items: stretch !important;
    }

    .report-action-marker + div[data-testid="stHorizontalBlock"] .stDownloadButton > button,
    .report-action-marker + div[data-testid="stHorizontalBlock"] .stButton > button {
        min-height: 40px !important;
        height: 40px !important;
    }

    .report-action-marker + div[data-testid="stHorizontalBlock"] > div:nth-child(2) .stButton > button {
        background: #2d6a9f !important;
        color: #ffffff !important;
        border-color: #2d6a9f !important;
    }

    .report-action-marker + div[data-testid="stHorizontalBlock"] > div:nth-child(2) .stButton > button:hover {
        background: #1a4f7a !important;
        border-color: #1a4f7a !important;
        color: #ffffff !important;
    }

    /* 患者档案 - 权限管理：修改白底、删除红底 */
    .archive-perm-marker + div[data-testid="stHorizontalBlock"] {
        gap: 12px !important;
        align-items: stretch !important;
    }

    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:first-child button[data-testid="stBaseButton-secondary"],
    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:first-child .stButton > button {
        background: #ffffff !important;
        color: #31333f !important;
        border: 1px solid #d0d5dd !important;
    }

    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:first-child button[data-testid="stBaseButton-secondary"]:hover,
    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:first-child .stButton > button:hover {
        background: #f8fafc !important;
        border-color: #d0d5dd !important;
        color: #31333f !important;
    }

    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:last-child button[data-testid="stBaseButton-primary"],
    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:last-child .stButton > button[kind="primary"] {
        background: #ff4b4b !important;
        color: #ffffff !important;
        border: 1px solid #ff4b4b !important;
    }

    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:last-child button[data-testid="stBaseButton-primary"]:hover,
    .archive-perm-marker + div[data-testid="stHorizontalBlock"] > div:last-child .stButton > button[kind="primary"]:hover {
        background: #e03e3e !important;
        border-color: #e03e3e !important;
        color: #ffffff !important;
    }
</style>
"""


def inject_styles():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown('<div class="bottom-footer">AI医学影像辅助诊断系统</div>', unsafe_allow_html=True)


def _do_logout() -> None:
    from frontend.session_auth import clear_auth_from_browser, clear_auth_snapshot

    clear_auth_snapshot()
    clear_auth_from_browser()
    st.session_state.current_page = "login"
    st.session_state.user_role = None
    st.session_state.username = None
    st.session_state._browser_auth_checked = False
    st.rerun()


def render_doctor_header(current_page: str):
    """患者档案、退出登录在「当前登录」文字左侧"""
    name = st.session_state.get("display_name", "")
    st.markdown('<div class="header-row-marker"></div>', unsafe_allow_html=True)
    _spacer, c_kb, c_archive, c_logout, c_login = st.columns([5.2, 1.3, 1.3, 1.3, 2.6])

    with c_kb:
        btn_type = "primary" if current_page == "medical_knowledge" else "secondary"
        if st.button("医学知识库", key="header_kb", type=btn_type, use_container_width=True):
            st.session_state.current_page = "medical_knowledge"
            from frontend.session_auth import save_auth_snapshot

            save_auth_snapshot()
            st.rerun()

    with c_archive:
        btn_type = "primary" if current_page == "patient_archive" else "secondary"
        if st.button("患者档案", key="header_archive", type=btn_type, use_container_width=True):
            st.session_state.archive_view_id = None
            st.session_state.current_page = "patient_archive"
            from frontend.session_auth import save_auth_snapshot

            save_auth_snapshot()
            st.rerun()

    with c_logout:
        if st.button("退出登录", key="header_logout", type="secondary", use_container_width=True):
            _do_logout()

    with c_login:
        st.markdown(
            f'<div class="login-text">当前登录：医生-{name}</div>',
            unsafe_allow_html=True,
        )


def render_patient_header():
    """退出登录在「当前登录」文字左侧"""
    name = st.session_state.get("display_name", "")
    st.markdown('<div class="header-row-marker"></div>', unsafe_allow_html=True)
    _spacer, c_logout, c_login = st.columns([8.1, 1.3, 2.6])

    with c_logout:
        if st.button("退出登录", key="patient_header_logout", type="secondary", use_container_width=True):
            _do_logout()

    with c_login:
        st.markdown(
            f'<div class="login-text">当前登录：患者-{name}</div>',
            unsafe_allow_html=True,
        )


def render_user_badge():
    if st.session_state.get("logged_in") and st.session_state.get("user_role") == "patient":
        render_patient_header()


def _render_nav(pages: list, current_page: str, prefix: str, *, include_logout: bool = True):
    st.markdown('<div class="nav-row-marker"></div>', unsafe_allow_html=True)
    nav_pages = list(pages)
    if include_logout:
        nav_pages.append(("logout", "退出登录"))
    cols = st.columns(len(nav_pages))
    for col, (page_id, label) in zip(cols, nav_pages):
        with col:
            btn_type = "primary" if page_id == current_page else "secondary"
            if st.button(label, key=f"{prefix}_nav_{page_id}", type=btn_type, use_container_width=True):
                if page_id == "logout":
                    _do_logout()
                elif page_id != current_page:
                    _persist_workflow_step()
                    if page_id == "patient_entry":
                        st.session_state.needs_form_clear = True
                        st.session_state.view_record_id = None
                    if page_id == "result_storage":
                        st.session_state.storage_view_id = None
                    st.session_state.current_page = page_id
                    from frontend.session_auth import save_auth_snapshot

                    save_auth_snapshot()
                    st.rerun()


def render_doctor_nav(current_page: str):
    render_doctor_header(current_page)
    _render_nav(DOCTOR_PAGES, current_page, "doctor", include_logout=False)


def render_patient_nav(current_page: str):
    _render_nav(PATIENT_PAGES, current_page, "patient", include_logout=False)


def _persist_workflow_step():
    wf = st.session_state.get("workflow") or {}
    rid = wf.get("record_id")
    if rid:
        from database.db import persist_workflow_step

        persist_workflow_step(rid)


def go_to(page_id: str, patient_entry_source: str | None = None):
    _persist_workflow_step()
    if page_id == "patient_entry":
        st.session_state.needs_form_clear = True
        st.session_state.view_record_id = None
    if page_id == "patient_archive":
        st.session_state.archive_view_id = None
    if page_id == "result_storage":
        st.session_state.storage_view_id = None
    st.session_state.current_page = page_id
    from frontend.session_auth import save_auth_snapshot

    save_auth_snapshot()
    st.rerun()
