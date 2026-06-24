"""页面内患者账户：搜索输入框 + 下拉选择"""
import streamlit as st

from database.db import list_patient_accounts, list_records_by_account, load_patient_into_workflow


def _filter_accounts(accounts: list[str], keyword: str) -> list[str]:
    if not keyword.strip():
        return accounts
    kw = keyword.strip().lower()
    return [a for a in accounts if kw in a.lower()]


def render_account_picker(key_prefix: str, auto_load_record: bool = False):
    all_accounts = list_patient_accounts()
    if not all_accounts:
        return ""

    st.markdown('<div class="account-picker-row">', unsafe_allow_html=True)
    c1, c2 = st.columns([3, 2])

    with c1:
        search = st.text_input(
            "患者账户",
            value=st.session_state.get(f"{key_prefix}_search", ""),
            placeholder="输出患者账户",
            key=f"{key_prefix}_search_input",
            label_visibility="collapsed",
        )
        st.session_state[f"{key_prefix}_search"] = search

    filtered = _filter_accounts(all_accounts, search)

    with c2:
        if not filtered:
            st.selectbox(
                "选择患者账户",
                ["无匹配账户"],
                disabled=True,
                key=f"{key_prefix}_select_empty",
                label_visibility="collapsed",
            )
            picked = None
        else:
            options = ["请选择患者账户"] + filtered
            current = st.session_state.get("selected_patient_account", "")
            if current in filtered:
                default_idx = options.index(current)
            elif len(filtered) == 1:
                default_idx = 1
            elif search.strip() and filtered:
                default_idx = 1
            else:
                default_idx = 0

            picked = st.selectbox(
                "选择患者账户",
                options,
                index=default_idx,
                key=f"{key_prefix}_select",
                label_visibility="collapsed",
            )

    st.markdown("</div>", unsafe_allow_html=True)

    if picked and picked != "请选择患者账户":
        st.session_state.selected_patient_account = picked
        if auto_load_record:
            last_key = f"{key_prefix}_loaded_account"
            wf = st.session_state.workflow
            wf_rid = wf.get("record_id")
            wf_account = (wf.get("patient_account") or "").strip()
            active_same_account = bool(wf_rid and wf_account == picked)
            if active_same_account:
                st.session_state[last_key] = picked
            elif st.session_state.get(last_key) != picked:
                records = list_records_by_account(picked)
                if records:
                    loaded = load_patient_into_workflow(records[0])
                    wf.update(loaded)
                    st.session_state.workflow = wf
                st.session_state[last_key] = picked
            records = list_records_by_account(picked)
            if records:
                st.caption(
                    f"已载入 **{picked}** 最近病历：{records[0].get('patient_name', '')} "
                    f"（{records[0].get('workflow_step', '')}）"
                )
            else:
                st.caption(f"账户 **{picked}** 已选择，暂无已存病历")

    return st.session_state.get("selected_patient_account", "")
