from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DATA_DIR = Path("data")
DB_DIR = "chroma_db"
EMBEDDING_MODEL = "nomic-embed-text"


def ingest_pdfs() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdf_files = list(DATA_DIR.glob("*.pdf"))
    if not pdf_files:
        return 0

    docs = []
    for pdf_path in pdf_files:
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        for page in pages:
            page.metadata["source_file"] = pdf_path.name
            page.metadata["page_number"] = page.metadata.get("page", 0) + 1
        docs.extend(pages)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
    )
    return len(chunks)


if __name__ == "__main__":
    total = ingest_pdfs()
    print(f"Indexed {total} chunks into {DB_DIR}/")
