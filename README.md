# Smart Document Insights

A multimodal RAG (Retrieval-Augmented Generation) application that lets you upload PDF documents and ask questions about their content in natural language.

## How it works

1. **Upload** a PDF from the interface
2. The document is automatically **chunked and vectorized** using Gemini embeddings
3. Vectors are stored in **PostgreSQL + pgvector**
4. **pgvector** retrieves up to 20 candidate chunks by cosine similarity.
5. A multilingual **cross-encoder** reranks the candidates, and **Gemini** generates an answer using up to five of the highest-ranked chunks.

```
[PDF upload] → [chunking] → [Gemini embeddings] → [pgvector storage]
                                                          ↓
[User question] → [embed question] → [cosine search] → [cross-encoder reranking] → [Gemini generation] → [Answer]
```

### Cross-encoder reranking

The reranker reads the question and each candidate chunk together, then scores how relevant that chunk is to the question. This gives passages lower in the initial vector ranking a chance to reach the context sent to Gemini. The app displays the selected excerpts in reranked order, with bars showing their original cosine similarity scores.

The first query with at least two candidate passages loads the model and downloads its weights from Hugging Face if they are missing from the local cache. Subsequent queries reuse the loaded model within the same process.

## Stack

| Component | Technology |
|---|---|
| LLM & Embeddings | Google Gemini (`gemini-2.5-flash` + `gemini-embedding-2`) |
| Vector database | PostgreSQL 16 + pgvector |
| Reranking | Sentence Transformers with [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) |
| Frontend | Streamlit |
| Infrastructure | Docker |

## Prerequisites

- Python 3.10+
- Docker Desktop
- A [Google AI Studio](https://aistudio.google.com/apikey) API key

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/Gegegithub/smart-document-insights.git
cd smart-document-insights
```

**2. Create a virtual environment and install dependencies**
```bash
python -m venv venv
venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

**3. Configure environment variables**

Create a `.env` file at the root:
```
GOOGLE_API_KEY=your_api_key_here
PG_HOST=localhost
PG_PORT=5433
PG_DB=ragdb
PG_USER=raguser
PG_PASSWORD=ragpass
```

**4. Start the database**
```bash
docker-compose up -d
```

**5. Initialize the database schema**
```bash
python init_db.py
```

**6. Launch the app**
```bash
streamlit run app.py
```

## Usage

1. Open [http://localhost:8501](http://localhost:8501)
2. Upload a PDF using the file uploader — ingestion starts automatically
3. Once indexed, type your question and click **Search**
4. Read the generated answer and expand the source excerpts to inspect the passages used as context.

## Notes

- The same document cannot be ingested twice (checked against the database)
- The `data/` folder stores uploaded PDFs locally
- Embedding rate limit on the free tier is 100 requests/minute — large documents are handled automatically with retry logic
