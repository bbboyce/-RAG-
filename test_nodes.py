import sys
from state import GraphState
from nodes import retrieve_documents, grade_relevance  # 确保你的函数名叫 grade_documents

def start_interactive_chat():
    print("==================================================")
    print("🤖 欢迎来到行政类自主修正 RAG 系统 (终端交互版)")
    print("输入 'quit'、'exit' 或 'q' 可以随时退出系统。")
    print("==================================================")

    # 💡 引入无限循环，让你可以一直问问题，直到你想退出
    while True:
        # 在终端打印一个提示符，等待用户敲击键盘输入问题
        user_input = input("\n👤 请输入您想咨询的行政/人事问题: ")
        
        # 移除输入内容前后的空格
        user_input = user_input.strip()
        
        # 退出条件判断
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 再见！系统正在关闭...")
            sys.exit()
            
        # 如果用户什么都没输入就按了回车，提醒他重新输入
        if not user_input:
            print("⚠️ 输入不能为空，请输入具体问题。")
            continue

        print("\n⏳ 系统接收到问题，正在流转节点...")
        
        # 1. 动态动态构建状态字典！把刚才你亲手输入的 user_input 塞给 question
        current_state: GraphState = {
            "question": user_input,
            "documents": [],
            "generation": "",
            "web_search": "No"
        }
        
        try:
            # 1. 调度检索节点
            retrieval_output = retrieve_documents(current_state)
            current_state.update(retrieval_output)
            
            # 2. 调度大模型裁判节点
            grader_output = grade_relevance(current_state)
            current_state.update(grader_output)
            
            # =====================================================================
            # 🔥🔥🔥 新增：3. 调度刚刚写好的生成答案节点！
            # =====================================================================
            # 从 nodes 导入 generate 函数（别忘了在 test_nodes.py 顶部加上 from nodes import generate）
            from nodes import generate 
            
            gen_output = generate(current_state)
            current_state.update(gen_output) # 把生成的答案同步到状态包里
            
            # 4. 实时把最终答案奉献给主人！
            print("\n📊 ===== 🤖 大模型最终核心回答 =====")
            print(current_state["generation"]) # 👈 打印出真实的最终答案！
            print("======================================")
            print(f"🚨 调试信息 -> 网页搜索信号灯状态: 【{current_state['web_search']}】")
            
        except Exception as e:
            print(f"❌ 系统流转时发生错误: {e}")

if __name__ == "__main__":
    start_interactive_chat()