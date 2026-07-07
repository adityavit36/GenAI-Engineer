import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")

UPLOAD_DIR = "backend/uploaded_docs"

FAISS_INDEX_PATH = "backend/faiss_index"

EMBEDDING_MODEL = "gemini-embedding-2-preview"

CHAT_MODEL = "gemini-2.5-flash"