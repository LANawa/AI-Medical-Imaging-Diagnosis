import streamlit as st

from database.db import get_diagnosis_statistics


def render():
    st.markdown('<div class="page-title">统计分析</div>', unsafe_allow_html=True)
    st.caption("AI 辅助诊断准确率、分析效率与病种分布")

    stats = get_diagnosis_statistics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("病历总数", stats["total_records"])
    c2.metric("已完成流程", stats["completed_records"])
    c3.metric("AI 诊断一致率", f"{stats['ai_accuracy_pct']}%")
    c4.metric("平均分析耗时", f"{stats['avg_analysis_sec']} 秒")

    c5, c6, c7 = st.columns(3)
    c5.metric("待审核", stats["pending_review"])
    c6.metric("医生反馈样本", stats["feedback_count"])
    c7.metric("典型案例数", stats["case_count"])

    st.divider()
    st.markdown("##### 按检查类型统计（医生反馈）")
    by_exam = stats.get("by_exam_type", {})
    if by_exam:
        rows = []
        for et, v in by_exam.items():
            acc = round(v["agreed"] / v["total"] * 100, 1) if v["total"] else 0
            rows.append({"检查类型": et, "反馈数": v["total"], "一致数": v["agreed"], "一致率%": acc})
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("暂无医生反馈数据，完成医生审核后将自动统计")

    st.markdown("##### 确诊病种分布")
    by_disease = stats.get("by_disease", {})
    if by_disease:
        st.bar_chart(by_disease)
    else:
        st.info("暂无病种统计数据")

    st.markdown(
        """
        <div class="form-card">
        <p><b>说明</b></p>
        <ul>
            <li><b>AI 诊断一致率</b>：医生审核时 AI 预测与医生确诊一致的占比</li>
            <li><b>平均分析耗时</b>：从发起 AI 分析到返回结果的平均秒数</li>
            <li><b>典型案例</b>：全流程完成后自动入库，供案例库检索</li>
            <li><b>模型迭代</b>：医生反馈数据已持久化，可用于后续 TextCNN 再训练</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
