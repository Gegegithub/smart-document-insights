import os
import time
from dotenv import load_dotenv
from google import genai
from PIL import Image

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY"),
    http_options={"api_version": "v1"}
)

EMBED_MODEL = "gemini-embedding-2"
GEN_MODEL   = "gemini-2.5-flash"

def embed_text(text: str) -> list[float]:
    for attempt in range(6):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL,
                contents=text
            )
            return result.embeddings[0].values
        except Exception as e:
            if "RESOURCE_EXHAUSTED" in str(e):
                wait = 2 ** attempt  # 1s, 2s, 4s, 8s, 16s, 32s
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Embedding failed after 6 attempts")

def caption_image(path: str) -> str:
    img = Image.open(path)
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=["Décris clairement cette image en 2-3 phrases utiles pour la recherche.", img]
    )
    return response.text.strip()
