import streamlit as st


def render():
    st.markdown('<div class="page-title">首页</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="form-card">
            <h3>欢迎使用 AI 医学影像辅助诊断系统</h3>
            <p>本系统模拟完整辅助诊断流程，上传影像图片后由 ResNet 图像模型自动分析，辅助医生完成诊断决策。</p>
            <p class="disclaimer">⚠️ 本系统仅为课程设计模拟，不能替代专业医生的诊断，最终诊断结果以医生为准。</p>
            <br>
            <p><b>标准流程（7 步）：</b></p>
            <ol>
                <li>患者信息录入</li>
                <li>影像上传（必须上传图片）</li>
                <li>AI 分析（ResNet 图像模型）</li>
                <li>诊断建议生成</li>
                <li>医生审核</li>
                <li>报告生成（PDF / 打印）</li>
                <li>结果存储</li>
            </ol>
            <p><b>扩展功能：</b>医学知识库、患者档案、典型案例库、统计分析、按检查类型 AI 分析</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        start = st.button("开始新诊断流程", type="primary", use_container_width=True)
    if start:
        from frontend.session import default_workflow

        st.session_state.workflow = default_workflow()
        st.session_state.view_record_id = None
        st.session_state.current_page = "patient_entry"
        st.rerun()
