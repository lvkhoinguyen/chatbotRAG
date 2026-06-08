import os

import streamlit as st

from rag import (
    add_pdf_to_db,
    ask_question,
)

UPLOAD_DIR = "uploads"

os.makedirs(
    UPLOAD_DIR,
    exist_ok=True
)

st.set_page_config(
    page_title="RAG Chatbot",
    layout="wide"
)

st.title("📚 RAG Chatbot (Gemini)")

# ------------------
# Upload PDF
# ------------------

uploaded_files = st.file_uploader(
    "Upload PDF",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    for file in uploaded_files:

        save_path = os.path.join(
            UPLOAD_DIR,
            file.name
        )

        if not os.path.exists(save_path):

            with open(
                save_path,
                "wb"
            ) as f:
                f.write(file.getbuffer())

            chunks = add_pdf_to_db(save_path)

            st.success(f"{file.name}: {chunks} chunks")

# ------------------
# Chat History
# ------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------
# User Question
# ------------------

question = st.chat_input("Nhập câu hỏi...")

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    answer, citations = ask_question(question)

    final_answer = answer

    if citations:
        citation_text = "\n".join(
            [
                f"- {c}"
                for c in citations
            ]
        )

        final_answer += (
            "\n\n### Nguồn tham khảo\n"
            + citation_text
        )

    with st.chat_message("assistant"):
        st.markdown(final_answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
        }
    )
