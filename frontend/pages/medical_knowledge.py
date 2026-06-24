import json
from pathlib import Path

import streamlit as st

from knowledge.exam_config import EXAM_TYPES, get_disease_classes
from knowledge.knowledge_base import get_disease_info, list_all_diseases

ROOT = Path(__file__).resolve().parent.parent.parent
LEARNED_PATH = ROOT / "data" / "医学知识库" / "knowledge_learned.json"


def _learned_meta() -> dict:
    if not LEARNED_PATH.exists():
        return {}
    with open(LEARNED_PATH, encoding="utf-8") as f:
        data = json.load(f)
    return {
        "updated_at": data.get("updated_at", ""),
        "disease_count": data.get("disease_count", 0),
    }


def _render_detail(exam_type: str, disease: str) -> None:
    info = get_disease_info(disease)
    st.markdown(f"### {disease}")
    st.caption(f"检查类型：{exam_type}")

    st.markdown("**影像特征**")
    st.write(info.get("features") or "暂无")

    criteria = info.get("diagnostic_criteria")
    if criteria:
        st.markdown("**诊断标准**")
        st.write(criteria)

    diff = info.get("differential") or []
    st.markdown("**鉴别诊断**")
    st.write("、".join(diff) if diff else "无")

    st.markdown("**治疗原则**")
    st.write(info.get("treatment") or "请结合临床进一步评估")

    examples = info.get("example_descriptions") or []
    if examples:
        st.markdown("**典型影像描述参考**")
        for i, text in enumerate(examples[:5], 1):
            st.markdown(f"{i}. {text}")

    sources = info.get("sources") or []
    if sources:
        st.caption(f"知识来源：{', '.join(sources)}")


def render():
    meta = _learned_meta()
    st.markdown('<div class="page-title">医学知识库</div>', unsafe_allow_html=True)
    st.caption(
        "系统已学习的常见疾病影像特征、诊断标准与治疗原则；"
        "在 AI 分析时自动引用，辅助医生决策。"
    )
    if meta.get("updated_at"):
        st.caption(
            f"已学习 {meta.get('disease_count', len(list_all_diseases()))} 个病种 "
            f"｜ 更新于 {meta['updated_at']}"
        )

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        exam_filter = st.selectbox("检查类型", ["全部"] + EXAM_TYPES, key="kb_exam")
    with c2:
        disease_q = st.text_input("病种搜索", placeholder="如：肺炎、胆囊炎", key="kb_search")
    with c3:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        view_mode = st.selectbox("浏览方式", ["按检查类型", "病种列表"], key="kb_mode")

    exam_list = EXAM_TYPES if exam_filter == "全部" else [exam_filter]
    total = 0

    if view_mode == "病种列表":
        diseases: list[tuple[str, str]] = []
        for exam in exam_list:
            for disease in get_disease_classes(exam):
                if disease_q and disease_q.strip() not in disease:
                    continue
                diseases.append((exam, disease))
        st.caption(f"共 {len(diseases)} 条知识条目")
        for exam, disease in diseases:
            total += 1
            label = f"{disease} ｜ {exam}"
            with st.expander(label, expanded=False):
                _render_detail(exam, disease)
        return

    for exam in exam_list:
        diseases = get_disease_classes(exam)
        if disease_q:
            diseases = [d for d in diseases if disease_q.strip() in d]
        if not diseases:
            continue
        st.markdown(f"#### {exam}")
        for disease in diseases:
            total += 1
            with st.expander(disease, expanded=False):
                _render_detail(exam, disease)

    if total == 0:
        st.info("未找到匹配的病种知识，请调整筛选条件。")
