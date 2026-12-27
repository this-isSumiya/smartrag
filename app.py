from pathlib import Path
import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

DB_DIR = "chroma_db"
DATA_DIR = Path("data")
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"

st.set_page_config(page_title="SmartRAG — Offline AI Assistant", layout="wide")
st.title("SmartRAG — Private Offline AI Assistant")
st.caption("Local RAG powered by Ollama (llama3.2:3b + nomic-embed-text) & ChromaDB")


@st.cache_resource
def load_vectorstore() -> Chroma:
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)


def format_docs(docs) -> str:
    formatted = []
    for d in docs:
        src = d.metadata.get("source_file", "unknown")
        page = d.metadata.get("page_number", "?")
        formatted.append(f"[{src} | p.{page}]\n{d.page_content}")
    return "\n\n---\n\n".join(formatted)


with st.sidebar:
    st.header("Knowledge Base")
    pdf_files = sorted(DATA_DIR.glob("*.pdf")) if DATA_DIR.exists() else []
    st.write(f"PDF files in `data/`: **{len(pdf_files)}**")
    for pdf in pdf_files:
        st.write(f"- {pdf.name}")

    top_k = st.slider("Retrieved chunks (k)", min_value=2, max_value=8, value=4)
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if not Path(DB_DIR).exists():
    st.error("`chroma_db/` পাওয়া যায়নি। আগে `python ingest.py` চালান।")
    st.stop()

vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
llm = ChatOllama(model=LLM_MODEL, temperature=0.2)

prompt = ChatPromptTemplate.from_template(
    """You are SmartRAG, a helpful offline assistant. Answer the user's question strictly using the provided context.
If the context does not contain enough information, say clearly that you don't know based on the indexed documents.
Cite the source file and page number inline when possible.

Context:
{context}

Question:
{question}

Answer:"""
)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.write(s)

question = st.chat_input("আপনার PDF ডকুমেন্ট নিয়ে প্রশ্ন করুন...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking locally..."):
            retrieved_docs = retriever.invoke(question)
            answer = rag_chain.invoke(question)
            sources = [
                f"**{d.metadata.get('source_file', 'unknown')}** (Page {d.metadata.get('page_number', '?')}): {d.page_content[:220].strip()}..."
                for d in retrieved_docs
            ]
            st.markdown(answer)
            with st.expander("Sources"):
                for s in sources:
                    st.write(s)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
