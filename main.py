import sys
from typing import Dict, TypedDict, List
from langgraph.graph import StateGraph, END

# 导入修正后的 3 个节点
from nodes import retrieve_documents, grade_relevance, generate, web_search_node

# 1. 定义健全的图状态（State）
class GraphState(TypedDict):
    question: str      # 用户问题
    context: List[str] # 修改点：这里必须声明为 List[str]，因为捞出来的是文档数组
    answer: str        # 最终输出的答案
    web_search: str    # 裁判网络搜索信号
    history: List[str] # 运行轨迹追踪
# 2. 编写路由决策函数（Conditional Edge 判断走哪条路）
def decide_to_generate(state: GraphState) -> str:
    """根据裁判打分结果，决定是去生成答案，还是直接结束/去搜索"""
    search_signal = state.get("web_search", "no")
    if search_signal == "yes":
        print("🔀 [Router] 裁判判定资料全不相关，流程直接导向结束（未来可对接联网搜索）")
        return "web_search"
    else:
        print("🔀 [Router] 核心资料校验通过，流向生成节点...")
        return "generate"

# 3. 构建 LangGraph 状态图
workflow = StateGraph(GraphState)

# （1） 注册三个节点
workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grader", grade_relevance)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate)

# （2） 建立拓扑连线
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grader")  # 检索完先让裁判审查

# （3）核心亮点：加入条件路由线
workflow.add_conditional_edges(
    "grader",
    decide_to_generate,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)
workflow.add_edge("web_search","generate")
workflow.add_edge("generate", END)

# （4）编译图
app = workflow.compile()


# 4. 终端对话交互界面 (CLI)
def run_rag_agent():
    print("="*50)
    print("🚀 欢迎使用行政类自主修正双语 RAG 系统 (LangGraph 驱动)")
    print("输入 'quit' 或 'exit' 可退出系统。")
    print("="*50)
    
    while True:
        try:
            user_input = input("\n👤 员工提问: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["quit", "exit"]:
                print("👋 再见，系统正在安全关闭...")
                break
                
            # 初始化状态，给 context 一个干净的列表
            initial_state = {
                "question": user_input,
                "context": [],
                "answer": "",
                "web_search": "no",
                "history": []
            }
            
            print("⏳ 智能 Agent 正在思考和调度逻辑树...")
            final_state = app.invoke(initial_state)
            
            print("\n" + "="*40 + " [裁判最终合规答复] " + "="*40)
            # 🌟 兜底显示答案
            final_answer = final_state.get("answer")
            if not final_answer:
                final_answer = "抱歉，通过公司现有的规章制度审查，未找到能回答您问题的相关规定。"
            print(final_answer)
            print("="*100)
            print(f"🧩 运行轨迹追踪: {' ➡️ '.join(final_state.get('history', []))}")
            
        except KeyboardInterrupt:
            print("\n👋 收到中断信号，正在退出...")
            break
        except Exception as e:
            print(f"\n⚠️ 运行时发生意外错误: {e}")

if __name__ == "__main__":
    run_rag_agent()