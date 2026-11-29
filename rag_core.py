from contextlib import closing
from functools import lru_cache

from dotenv import load_dotenv
from db import get_conn
from gemini_utils import embed_text, client, GEN_MODEL

load_dotenv()

RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
RERANK_CANDIDATES = 20


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANK_MODEL)


def retrieve(query: str, k=5):
    q_emb = embed_text(query)
    with closing(get_conn()) as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT source, chunk, modality,
                   1 - (embedding <=> %s::vector) AS score
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (q_emb, q_emb, k))
        return cur.fetchall()

def answer(query: str, k=5):
    candidates = retrieve(query, k=max(k, RERANK_CANDIDATES))
    if len(candidates) > 1:
        pairs = [(query, chunk) for _, chunk, _, _ in candidates]
        scores = get_reranker().predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(scores, candidates), key=lambda item: item[0], reverse=True)
        rows = [row for _, row in ranked[:k]]
    else:
        rows = candidates[:k]
    context = "\n\n".join([f"[{m}] {c}" for _, c, m, _ in rows])

    prompt = f"""
    You are a document assistant. Answer strictly based on the context below.
    IMPORTANT: Detect the language of the question and reply ONLY in that language. Do not translate or switch language under any circumstance.

    Context:
    {context}

    Question (language to use for your answer):
    {query}

    Answer:
    """

    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=prompt
    )
    return response.text, rows
