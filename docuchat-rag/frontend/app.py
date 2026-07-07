import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DocuChat - RAG Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocuChat - RAG-Based Document Q&A Chatbot")

st.write(
    "Upload a PDF or text document and ask natural-language questions. "
    "The chatbot retrieves relevant document chunks and generates grounded answers."
)

uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "txt"]
)

if uploaded_file is not None:
    if st.button("Upload and Index Document"):
        with st.spinner("Uploading and indexing document..."):
            files = {
                "file": (
                    uploaded_file.name,
                    uploaded_file.getvalue(),
                    uploaded_file.type
                )
            }

            response = requests.post(
                f"{BACKEND_URL}/upload",
                files=files
            )

            if response.status_code == 200:
                data = response.json()
                st.success(data["message"])
                st.write(f"Filename: {data['filename']}")
                st.write(f"Chunks created: {data['chunks_created']}")
            else:
                st.error(response.json().get("detail", "Upload failed"))


st.divider()

st.subheader("Ask a question from your document")

question = st.text_input(
    "Enter your question"
)

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching document and generating answer..."):
            response = requests.post(
                f"{BACKEND_URL}/chat",
                json={"question": question}
            )

            if response.status_code == 200:
                data = response.json()

                st.subheader("Answer")
                st.write(data["answer"])

                st.subheader("Retrieved Sources")
                for idx, source in enumerate(data["sources"], start=1):
                    with st.expander(f"Source {idx}"):
                        st.write(f"Page: {source['page']}")
                        st.write(source["preview"])
            else:
                st.error(response.json().get("detail", "Something went wrong"))