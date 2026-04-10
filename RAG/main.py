from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from ollama import chat

# ── Embeddings ────────────────────────────────────────────────────────────────
model = SentenceTransformer('all-MiniLM-L6-v2')

docs = [
    "El sistema RAG combina recuperación y generación para mejorar respuestas en IA.",
    "Python permite crear sistemas RAG con librerías como FAISS y Transformers.",
    "La indexación vectorial con FAISS facilita búsquedas eficientes en bases grandes."
]

embeddings = model.encode(docs)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# ── Retrieval ─────────────────────────────────────────────────────────────────
query = "¿Cómo funciona un sistema RAG con Python?"
query_vec = model.encode([query])
top_k = 2

distances, indices = index.search(np.array(query_vec), top_k)
relevant_docs = [docs[i] for i in indices[0]]

print("Documentos relevantes:", relevant_docs)

# ── Generación con Ollama ─────────────────────────────────────────────────────
context = "\n".join(relevant_docs)

response = chat(
    model="llama3.2",
    messages=[
        {
            "role": "system",
            "content": "Responde SOLO usando la información del contexto. Si la respuesta no está en el contexto, di 'No tengo esa información'."
        },
        {
            "role": "user",
            "content": f"Contexto:\n{context}\n\nPregunta: {query}"
        }
    ]
)

print("Respuesta generada:", response["message"]["content"])