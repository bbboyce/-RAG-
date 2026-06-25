import os
import shutil
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# 1. 基础绝对路径与模型配置
DATA_PATH = "/Users/leon/Desktop/项目资料/行政类自主修正RAG系统/content"          
CHROMA_PATH = "/Users/leon/Desktop/项目资料/行政类自主修正RAG系统/chroma_db"    
MODEL_NAME = "nomic-embed-text" 
BATCH_SIZE = 200  

def build_english_vector_db():
    print(" 1. 开始加载本地 GitLab 英文规章制度...")
    loader = DirectoryLoader(DATA_PATH, glob="**/*.md", loader_cls=UnstructuredMarkdownLoader)
    raw_documents = loader.load()

    print("\n 2. 开始进行文本切片 (Chunking)...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=60)
    english_chunks = text_splitter.split_documents(raw_documents)
    total_chunks = len(english_chunks)
    print(f" 原始英文文档被成功切分为 {total_chunks} 个碎片。")

    # 清理旧库，确保新库干净
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
        print("\n 已清理旧的向量数据库。")

    print("\n 3. 开始分批计算英文向量并写入本地 Chroma 数据库...")
    embeddings = OllamaEmbeddings(model=MODEL_NAME)
    vector_store = None

    # 分批写入循环
    for i in range(0, total_chunks, BATCH_SIZE):
        end_idx = min(i + BATCH_SIZE, total_chunks)
        batch = english_chunks[i:end_idx]
        print(f" [Batch] 正在处理并写入文本块 {i} 到 {end_idx}...")
        
        if vector_store is None:
            vector_store = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_PATH
            )
        else:
            vector_store.add_documents(batch)
            
    print(f"\n 恭喜！纯英文向量数据库已通过 Batch 机制安全创建！保存在: {CHROMA_PATH}")
    return vector_store

if __name__ == "__main__":
    build_english_vector_db()