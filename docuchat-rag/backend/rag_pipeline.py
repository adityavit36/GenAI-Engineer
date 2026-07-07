import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from backend.config import (
    GOOGLE_API_KEY,
    FAISS_INDEX_PATH,
    EMBEDDING_MODEL,
    CHAT_MODEL,
)


def load_document(file_path: str) -> List[Document]:
    """
    Loads PDF or TXT file and converts it into LangChain Document objects.
    """

    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
        documents = loader.load()

    elif file_path.lower().endswith(".txt"):
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()

    else:
        raise ValueError("Unsupported file type. Only PDF and TXT files are supported.")

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits large documents into smaller chunks.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)
    return chunks


def get_embeddings():
    """
    Creates Gemini embedding model object.
    """

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GOOGLE_API_KEY
    )


def create_faiss_index(file_path: str) -> int:
    """
    Loads document, splits it, creates Gemini embeddings, and stores them in FAISS.
    """

    documents = load_document(file_path)
    chunks = split_documents(documents)

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    vector_store.save_local(FAISS_INDEX_PATH)

    return len(chunks)


def load_faiss_index():
    """
    Loads saved FAISS vector index from local disk.
    """

    embeddings = get_embeddings()

    vector_store = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


def ask_question(question: str) -> dict:
    """
    Retrieves relevant chunks from FAISS and asks Gemini to answer using only that context.
    """

    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError(
            "FAISS index not found. Please upload and index a document first."
        )

    vector_store = load_faiss_index()

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    relevant_docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in relevant_docs]
    )

    prompt = f"""
You are a helpful document question-answering assistant.

Answer the user's question using ONLY the context provided below.

Rules:
1. Do not use outside knowledge.
2. If the answer is not available in the context, say:
   "I could not find this information in the uploaded document."
3. Keep the answer clear and concise.
4. Mention important details from the document.

Context:
{context}

Question:
{question}

Answer:
"""

    llm = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2
    )

    response = llm.invoke(prompt)

    sources = []

    for doc in relevant_docs:
        source_info = {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "preview": doc.page_content[:250]
        }
        sources.append(source_info)

    return {
        "answer": response.content,
        "sources": sources
    }