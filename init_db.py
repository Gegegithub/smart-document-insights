import os
import psycopg2
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()

def init():
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST"),
        port=os.getenv("PG_PORT"),
        dbname=os.getenv("PG_DB"),
        user=os.getenv("PG_USER"),
        password=os.getenv("PG_PASSWORD")
    )
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
        cur.execute("DROP TABLE IF EXISTS documents;")
        cur.execute("""
            CREATE TABLE documents (
                id        SERIAL PRIMARY KEY,
                source    TEXT         NOT NULL,
                chunk     TEXT         NOT NULL,
                modality  TEXT         NOT NULL,
                embedding vector(3072) NOT NULL
            );
        """)
    conn.commit()
    conn.close()
    print("Base initialisée avec succès.")

if __name__ == "__main__":
    init()
