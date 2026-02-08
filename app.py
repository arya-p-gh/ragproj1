import os
import streamlit as st
from rag import RAGIndexer
from web_search import web_search
from llm import generate_answer

st.set_page_config(page_title="RAG + Web Search Agent", page_icon="🔎", layout="wide")

# Optionally load secrets into environment for modules that read os.getenv
try:
    for k in [
        "OPENAI_API_KEY",
        "OPENAI_API_BASE",
        "SERPER_API_KEY",
        "LLM_MODEL",
        "EMBEDDING_MODEL",
        "DOCS_PATH",
        "TOP_K",
        "WEB_K",
        "LLM_TEMPERATURE",
    ]:
        if k in st.secrets and not os.getenv(k):
            os.environ[k] = str(st.secrets[k])
except Exception:
    pass

st.title("RAG + Web Search Agent")

with st.sidebar:
    st.header("Configuration")
    openai_key_present = bool(os.getenv("OPENAI_API_KEY"))
    serper_key_present = bool(os.getenv("SERPER_API_KEY"))
    st.write(f"OpenAI key: {'✅' if openai_key_present else '❌'}")
    st.write(f"Serper key: {'✅' if serper_key_present else '❌'}")
    st.write("Docs path: data/ (supports .txt/.md)")
    st.write("Model: " + os.getenv("LLM_MODEL","gpt-4o-mini"))
    st.caption("Set environment variables: OPENAI_API_KEY, SERPER_API_KEY, optional OPENAI_API_BASE, LLM_MODEL, EMBEDDING_MODEL.")

    if st.button("Rebuild Index"):
        try:
            st.cache_resource.clear()
            idx = RAGIndexer(docs_path=os.getenv("DOCS_PATH","data"))
            idx.build_index()
            st.success("Index rebuilt.")
        except Exception as e:
            st.error(f"Failed to rebuild index: {e}")

@st.cache_resource
def get_indexer():
    docs_path = os.getenv("DOCS_PATH", "data")
    indexer = RAGIndexer(docs_path=docs_path)
    indexer.ensure_index()
    return indexer

query = st.text_input("Enter your query", placeholder="Ask anything...")
run = st.button("Run Agent")

rag_col, web_col = st.columns(2)

if run and query.strip():
    with st.spinner("Retrieving context..."):
        indexer = get_indexer()
        rag_results = indexer.retrieve(query, top_k=int(os.getenv("TOP_K","5")))
        rag_chunks = [text for text, score in rag_results]

        web_results = web_search(query, num_results=int(os.getenv("WEB_K","5")))

    with st.spinner("Generating answer..."):
        answer = generate_answer(query, rag_chunks, web_results)

    st.subheader("Final Answer")
    st.write(answer)

    with rag_col:
        st.subheader("RAG Context")
        if rag_chunks:
            for i, chunk in enumerate(rag_chunks, start=1):
                with st.expander(f"Chunk {i}"):
                    st.write(chunk)
        else:
            st.info("No RAG context available. Add documents in data/docs.txt.")

    with web_col:
        st.subheader("Web Search Context")
        if web_results:
            for i, r in enumerate(web_results, start=1):
                with st.expander(f"Result {i}: {r.get('title','')[:60]}"):
                    st.write(r.get("snippet",""))
                    st.write(r.get("link",""))
        else:
            st.info("No web results (missing key or network error).")
else:
    st.info("Enter a query and click 'Run Agent'.")
