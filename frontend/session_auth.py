"""登录状态持久化：刷新页面后保持登录（localStorage + URL 恢复）"""
from __future__ import annotations

import base64
import json

import streamlit as st

AUTH_STORAGE_KEY = "med_auth"


def _encode_snapshot(snap: dict) -> str:
    raw = json.dumps(snap, ensure_ascii=False).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_token(token: str) -> dict | None:
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) and data.get("logged_in") else None
    except Exception:
        return None


def save_auth_snapshot():
    if st.session_state.get("logged_in"):
        st.session_state._auth_snapshot = {
            "logged_in": True,
            "username": st.session_state.get("username"),
            "user_role": st.session_state.get("user_role"),
            "display_name": st.session_state.get("display_name"),
            "current_page": st.session_state.get("current_page", "home"),
        }


def restore_auth_snapshot():
    snap = st.session_state.get("_auth_snapshot")
    if not snap or not snap.get("logged_in"):
        return
    for key, val in snap.items():
        if val is not None:
            st.session_state[key] = val


def apply_auth_snapshot(snap: dict):
    for key, val in snap.items():
        if val is not None:
            st.session_state[key] = val
    st.session_state._auth_snapshot = snap


def get_auth_token() -> str | None:
    snap = st.session_state.get("_auth_snapshot")
    if not snap or not snap.get("logged_in"):
        if st.session_state.get("logged_in"):
            save_auth_snapshot()
            snap = st.session_state.get("_auth_snapshot")
    return _encode_snapshot(snap) if snap else None


def clear_auth_snapshot():
    st.session_state._auth_snapshot = None
    st.session_state.logged_in = False


def try_restore_from_query() -> bool:
    """从 URL 参数恢复登录（由浏览器 localStorage 脚本写入）"""
    token = st.query_params.get("auth")
    if not token:
        return False

    params = dict(st.query_params)
    params.pop("auth", None)
    params.pop("auth_checked", None)
    st.query_params.from_dict(params)

    if token == "none":
        return False

    snap = _decode_token(token)
    if snap:
        apply_auth_snapshot(snap)
        return True
    return False


def inject_auth_restore_script():
    """未登录时检查 localStorage，有令牌则写回 URL 并刷新（不阻塞登录页渲染）"""
    import streamlit.components.v1 as components

    components.html(
        f"""
        <script>
        (function() {{
            try {{
                var win = window.top || window.parent || window;
                var u = new URL(win.location.href);
                if (u.searchParams.has("auth") || u.searchParams.get("auth_checked") === "1") return;
                var t = localStorage.getItem("{AUTH_STORAGE_KEY}");
                if (t) {{
                    u.searchParams.set("auth", t);
                }} else {{
                    u.searchParams.set("auth_checked", "1");
                }}
                win.location.replace(u.toString());
            }} catch (e) {{
                console.error("auth restore", e);
            }}
        }})();
        </script>
        """,
        height=0,
    )


def sync_auth_to_browser():
    """将当前登录状态写入浏览器 localStorage"""
    token = get_auth_token()
    if not token:
        return
    import streamlit.components.v1 as components

    safe_token = json.dumps(token)
    components.html(
        f"""
        <script>
        try {{
            localStorage.setItem("{AUTH_STORAGE_KEY}", {safe_token});
        }} catch (e) {{ console.error(e); }}
        </script>
        """,
        height=0,
    )


def clear_auth_from_browser():
    import streamlit.components.v1 as components

    components.html(
        f"""
        <script>
        try {{
            localStorage.removeItem("{AUTH_STORAGE_KEY}");
        }} catch (e) {{ console.error(e); }}
        </script>
        """,
        height=0,
    )
