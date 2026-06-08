import os
from pathlib import Path

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

from langchain_chroma import Chroma

load_dotenv()

UPLOAD_DIR = "uploads"
DB_PATH = "chroma_db_gemini_embedding"
EMBEDDING_MODEL = "models/gemini-embedding-001"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)


def load_vector_db():

    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )


def get_pdf_files():

    return sorted(Path(UPLOAD_DIR).glob("*.pdf"))


def ensure_vector_db():

    db = load_vector_db()

    if db._collection.count() > 0:
        return db

    pdf_files = get_pdf_files()

    for pdf_file in pdf_files:
        add_pdf_to_db(str(pdf_file))

    return load_vector_db()


def add_pdf_to_db(pdf_path):

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_documents(docs)

    db = load_vector_db()
    db.add_documents(chunks)

    return len(chunks)


def ask_question(question):

    db = ensure_vector_db()

    retriever = db.as_retriever(
        search_kwargs={"k": 4}
    )

    docs = retriever.invoke(question)

    if not docs:
        return (
            "Mình chưa có tài liệu nào trong kho để trả lời. Hãy upload PDF trước.",
            [],
        )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Bạn là trợ lý AI.

Chỉ được sử dụng thông tin trong context.

Nếu không tìm thấy câu trả lời,
hãy trả lời:

"Không có trong tài liệu."

CONTEXT:

{context}

QUESTION:

{question}
"""

    response = llm.invoke(prompt)

    citations = []

    for doc in docs:

        source = os.path.basename(
            doc.metadata.get("source", "")
        )

        page = doc.metadata.get("page", 0)

        citations.append(
            f"{source} - page {page + 1}"
        )

    return response.content, citations
