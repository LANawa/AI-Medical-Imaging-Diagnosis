import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from database.db import init_database
import frontend.components.layout as nav
from frontend.pages import (
    ai_analysis,
    case_library,
    diagnosis_suggestion,
    doctor_review,
    home,
    image_upload,
    login,
    medical_knowledge,
    patient_archive,
    patient_entry,
    patient_home,
    patient_pending,
    patient_report_view,
    patient_reports,
    patient_select,
    report_generation,
    result_storage,
    statistics,
)
from frontend.session import default_workflow
from frontend.session_auth import (
    inject_auth_restore_script,
    restore_auth_snapshot,
    save_auth_snapshot,
    sync_auth_to_browser,
    try_restore_from_query,
)

st.set_page_config(
    page_title="AI医学影像辅助诊断系统",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DOCTOR_PAGES = {
    "home": home.render,
    "patient_entry": patient_entry.render,
    "patient_archive": patient_archive.render,
    "image_upload": image_upload.render,
    "patient_select": patient_select.render,
    "ai_analysis": ai_analysis.render,
    "diagnosis_suggestion": diagnosis_suggestion.render,
    "doctor_review": doctor_review.render,
    "report_generation": report_generation.render,
    "result_storage": result_storage.render,
    "case_library": case_library.render,
    "medical_knowledge": medical_knowledge.render,
    "statistics": statistics.render,
}

PATIENT_PAGES = {
    "patient_home": patient_home.render,
    "patient_reports": patient_reports.render,
    "patient_pending": patient_pending.render,
    "patient_report_view": patient_report_view.render,
}


def _maybe_restore_login():
    """刷新后尝试恢复登录，仅执行一次浏览器检查"""
    if st.session_state.get("logged_in"):
        return

    if try_restore_from_query():
        st.rerun()

    if st.query_params.get("auth_checked") == "1":
        params = dict(st.query_params)
        params.pop("auth_checked", None)
        st.query_params.from_dict(params)
        st.session_state._browser_auth_checked = True
        return

    if not st.session_state.get("_browser_auth_checked"):
        inject_auth_restore_script()
        st.session_state._browser_auth_checked = True


def init_session():
    init_database()
    _maybe_restore_login()

    defaults = {
        "logged_in": False,
        "workflow": default_workflow(),
        "view_record_id": None,
        "archive_view_id": None,
        "patient_form_key": 0,
        "selected_patient_account": "",
        "needs_form_clear": True,
        "confirm_archive_delete": None,
        "storage_view_id": None,
        "confirm_delete_id": None,
        "archive_edit_id": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if not st.session_state.get("logged_in"):
        snap = st.session_state.get("_auth_snapshot")
        if snap and snap.get("logged_in"):
            restore_auth_snapshot()
        if "current_page" not in st.session_state:
            st.session_state.current_page = "login"
    elif st.session_state.get("current_page") in (None, "login"):
        role = st.session_state.get("user_role")
        st.session_state.current_page = "home" if role == "doctor" else "patient_home"


init_session()
nav.inject_styles()

if not st.session_state.logged_in:
    login.render()
    st.stop()

st.markdown('<div class="content-center">', unsafe_allow_html=True)

role = st.session_state.get("user_role")
if role == "doctor":
    nav.render_doctor_nav(st.session_state.current_page)
    renderer = DOCTOR_PAGES.get(st.session_state.current_page, home.render)
    renderer()
elif role == "patient":
    nav.render_patient_header()
    nav.render_patient_nav(st.session_state.current_page)
    renderer = PATIENT_PAGES.get(st.session_state.current_page, patient_home.render)
    renderer()
else:
    st.error("登录状态异常，请重新登录")
    st.session_state.logged_in = False
    st.session_state.current_page = "login"
    st.rerun()

st.markdown("</div>", unsafe_allow_html=True)

if st.session_state.get("logged_in"):
    save_auth_snapshot()
    sync_auth_to_browser()
