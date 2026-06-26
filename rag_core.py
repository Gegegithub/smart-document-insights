import os
from dotenv import load_dotenv
from google import genai
from db import get_conn
from gemini_utils import embed_text, client, GEN_MODEL

load_dotenv()

def retrieve(query: str, k=5):
    q_emb = embed_text(query)
    conn = get_conn()
    with conn.cursor() as cur:
        cur.execute("""
            SELECT source, chunk, modality,
                   1 - (embedding <=> %s::vector) AS score
            FROM documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (q_emb, q_emb, k))
        return cur.fetchall()

def answer(query: str, k=5):
    rows = retrieve(query, k=k)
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
