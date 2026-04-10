# Sistema RAG con Python — v1.0

Prototipo funcional de un sistema **RAG (Retrieval-Augmented Generation)** construido desde cero con Python. Combina búsqueda vectorial con un LLM local para responder preguntas basadas en documentos propios.

## ¿Qué hace?

Dado un conjunto de documentos, el sistema encuentra los más relevantes a una pregunta y genera una respuesta usando únicamente esa información, evitando alucinaciones del modelo.

## Flujo del sistema

Pregunta → Embedding → Búsqueda FAISS → Contexto → LLaMA 3.2 → Respuesta

## Stack tecnológico

| Librería | Rol |
|---|---|
| `sentence-transformers` | Genera embeddings del texto |
| `FAISS` | Base de datos vectorial (búsqueda por similitud) |
| `NumPy` | Manipulación de vectores |
| `Ollama + LLaMA 3.2` | Generación de respuestas (100% local) |

## Instalación

```bash
# 1. Crear entorno virtual
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install sentence-transformers faiss-cpu numpy ollama

# 3. Descargar el modelo LLM (solo una vez)
ollama pull llama3.2

# 4. Ejecutar
python main.py
```

## Estado del proyecto
✅ v1.0 — Prototipo funcional  
🔄 v1.1 — Ingesta de PDFs reales (en desarrollo)  
⏳ v1.2 — Persistencia del índice FAISS  
⏳ v2.0 — Interfaz web con Streamlit  

## Notas
- Todo corre localmente, sin API keys ni costos externos
- Primera iteración de un proyecto en evolución activa
- Documentación técnica completa disponible en el repositorio
