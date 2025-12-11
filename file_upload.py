import os
import sqlite3
from PyPDF2 import PdfReader
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

DB_PATH = "vector_store.db"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Initialize embedding model once
_model = None

def get_embedding_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            content TEXT,
            embedding BLOB
        )
    """)
    conn.commit()
    conn.close()

init_db()

def chunk_text(text, size=500, overlap=50):
    """Improved chunking with overlap"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i:i + size])
        if chunk.strip():
            chunks.append(chunk.strip())
    
    return chunks

def extract_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    elif path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    return ""

def add_file_to_index(path):
    text = extract_text(path)
    if not text.strip():
        return {"filename": os.path.basename(path), "num_chunks": 0}
    
    chunks = chunk_text(text, size=500, overlap=50)
    model = get_embedding_model()

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    for chunk in chunks:
        emb = model.encode(chunk)
        emb_blob = emb.tobytes()
        c.execute(
            "INSERT INTO chunks (filename, content, embedding) VALUES (?, ?, ?)",
            (os.path.basename(path), chunk, emb_blob)
        )

    conn.commit()
    conn.close()
    return {"filename": os.path.basename(path), "num_chunks": len(chunks)}

def search_chunks(query, top_k=5):
    """Search with better scoring"""
    model = get_embedding_model()
    query_emb = model.encode(query)

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT content, embedding FROM chunks")
    all_data = c.fetchall()
    conn.close()

    if not all_data:
        return []

    scores = []
    for content, emb_blob in all_data:
        emb = np.frombuffer(emb_blob, dtype=np.float32)
        sim = cosine_similarity([query_emb], [emb])[0][0]
        scores.append((sim, content))

    # Filter by minimum similarity threshold
    scores = [(s, c) for s, c in scores if s > 0.3]  # Only keep relevant chunks
    scores.sort(reverse=True, key=lambda x: x[0])
    
    return [content for _, content in scores[:top_k]]

def clear_index():
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    init_db()