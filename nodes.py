import os
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from duckduckgo_search import DDGS

# 基础配置
CHROMA_PATH = "./chroma_db"
embeddings = OllamaEmbeddings(model="nomic-embed-text")
db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
retriever = db.as_retriever(search_kwargs={"k": 3})

# 初始化大模型
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

# 定义裁判打分结构
class GradeAnswer(BaseModel):
    binary_score: str = Field(
        description="文档是否与问题相关？如果相关输入 'yes' ，不相关输入 'no'"
    )

structured_llm_grader = llm.with_structured_output(GradeAnswer)

# 1. 检索节点
def retrieve_documents(state: dict) -> dict:
    print("\n--- [Node: Retrieve] 开始从本地 GitLab 知识库检索相关文档 ---")
    user_question = state.get("question", "")
    
    search_results = retriever.invoke(user_question)
    text_document = [doc.page_content for doc in search_results]
    print(f"检索到 {len(text_document)} 个相关文档。")
    
    # 记录轨迹
    history = state.get("history", []) + ["retrieve"]
    return {"context": text_document, "history": history}

# 2. 裁判评估节点
def grade_relevance(state: dict) -> dict:
    print("\n--- [Node: Grader Documents] 开始评估检索到的文档相关性 ---")
    user_question = state.get("question", "")
    #  安全地从 context 列表中读取
    retrieved_docs = state.get("context", [])
    
    if not retrieved_docs:
        print(" 警告: 上一步未检索到任何文档！")
        return {"context": [], "web_search": "yes", "history": state.get("history", []) + ["grader"]}

    filtered_docs = []
    web_search_signal = "no"

    system_prompt = """你是一个严格的知识库文档审查裁判。
你的任务是判断用户提供的一段【参考文档】是否与用户的【问题】相关。
如果参考文档中包含了解答问题所需的关键词、背景或直接答案，请判定为相关（yes）。
否则，一律判定为不相关（no）。"""

    grader_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "问题: {question}\n\n参考文档: {document}")
    ]) 

    grader_chain = grader_prompt | structured_llm_grader

    for i, doc in enumerate(retrieved_docs):
        try:
            score = grader_chain.invoke({"question": user_question, "document": doc})
            grade = score.binary_score.lower().strip()
        except Exception:
            grade = "yes" # 降级容错机制

        if "yes" in grade:
            print(f"文档 {i+1} 被评为【相关】。")
            filtered_docs.append(doc)
        else:
            print(f" 文档 {i+1} 被评为【不相关】。")
        
    if not filtered_docs:
        print(" 没有相关文档被保留，开启网络搜索信号。")
        web_search_signal = "yes"
    else:
        print(f"共有 {len(filtered_docs)} 个相关文档通过筛选。")
        
    history = state.get("history", []) + ["grader"]
    return {"context": filtered_docs, "web_search": web_search_signal, "history": history}

# 3. 生成答案节点
def generate(state: dict) -> dict:
    print("\n--- [Node: Generate]  Qwen2.5 开始融会贯通，生成最终答案 ---")
    
    user_question = state.get("question", "")
    context_docs = state.get("context", [])
    
    # 确保拿到的是列表，进行安全拼接
    if isinstance(context_docs, list):
        context_str = "\n\n".join(context_docs)
    else:
        context_str = str(context_docs)
    
    system_prompt = """你是一位精通公司规范且能利用全网最新资讯的智能行政专家。
请根据下面提供的【参考资料】（包含公司内部文件或互联网最新搜索结果），严谨、礼貌地回答用户的【问题】。

【严格要求】：
1. 优先基于参考资料进行回答。如果参考资料是互联网实时资讯，请大大方方地利用里面的时间、新闻、天气等数据来回答用户。
2. 如果参考资料（无论是本地还是联网）里完全没有提到任何与问题相关的线索，请直接回答：“抱歉，根据目前掌握的内部手册及全网公开资料，我无法准确回答这个问题。”，切勿胡编乱造。
3. 无论参考资料是中文还是英文，请一律使用【中文】为用户解答，保持条理清晰。。"""

    gen_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "【参考资料】:\n{context}\n\n【用户问题】:\n{question}")
    ])
    
    gen_llm = ChatOllama(model="qwen2.5:7b", temperature=0.3)
    gen_chain = gen_prompt | gen_llm
    
    response = gen_chain.invoke({
        "context": context_str,
        "question": user_question
    })
    
    history = state.get("history", []) + ["generate"]
    #  核心修正：返回 "answer" 字段，完美对齐 GraphState
    return {"answer": response.content, "history": history}

# 4. 联网搜索节点（当本地知识库全军覆没时，启动该节点救场）
def web_search_node(state: dict) -> dict:
    print("\n --- [Node: Web Search] 本地找不到，开始连接互联网搜索答案 ---")
    user_question = state.get("question", "")
    
    web_results = []
    try:
        # 实例化免密联网搜索器
        with DDGS() as ddgs:
            # 自动搜索跟用户问题最相关的 3 条全网资讯
            results = ddgs.text(user_question, max_results=3)
            for r in results:
                title = r.get("title", "")
                body = r.get("body", "")
                web_results.append(f"【网页标题】: {title}\n【网页内容】: {body}")
                
        print(f"成功从互联网上捕获了 {len(web_results)} 条补充参考资料。")
    except Exception as e:
        print(f" 联网搜索由于网络原因暂时卡顿: {e}")
        web_results = ["(由于网络原因，未成功捕获到互联网实时资料)"]

    # 把互联网捞到的新资料，覆盖掉原本全是不相关的旧 context
    history = state.get("history", []) + ["web_search"]
    return {"context": web_results, "history": history}