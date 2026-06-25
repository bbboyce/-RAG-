import streamlit as st
from main import app 
st.set_page_config(page_title="公司行政智能大脑", page_icon="🤖")
st.title(" 内部行政类自主修正 RAG 系统")
st.caption(" 强力驱动：LangGraph + Qwen2.5 + 互联网实时检索")

# 初始化聊天历史
if "messages"  not in st.session_state:
    st.session_state.messages = []

# 渲染历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 用户输入
if user_input := st.chat_input("请问关于公司入职、周年礼品或考勤的问题..."):
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    # 调用 LangGraph
    with st.chat_message("assistant"):
        with st.spinner("⏳ 智能 Agent 正在检索并思考..."):
            initial_state = {
                "question": user_input,
                "context": [],
                "answer": "",
                "web_search": "no",
                "history": []
            }
            # 运行图
            final_state = app.invoke(initial_state)
            answer = final_state.get("answer") or "未能找到准确解答。"
            
            st.markdown(answer)
            # 顺便展示运行轨迹，彰显系统的硬核实力
            st.caption(f" 运行轨迹: {' ➡️ '.join(final_state.get('history', []))}")
            
    st.session_state.messages.append({"role": "assistant", "content": answer})