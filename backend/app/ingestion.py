import hashlib
import time
import uuid

import fitz  # PyMuPDF
from google import genai
from google.genai import types
from langfuse.decorators import observe
from pinecone import Pinecone, ServerlessSpec

from app.config import settings

ai_client = genai.Client(api_key=settings.GEMINI_API_KEY)
pc = Pinecone(api_key=settings.PINECONE_API_KEY)


def _get_index():
    if not pc.has_index(settings.PINECONE_INDEX_NAME):
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=settings.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.PINECONE_INDEX_NAME).status["ready"]:
            time.sleep(1)
    return pc.Index(settings.PINECONE_INDEX_NAME)


def _chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


@observe(name="pdf_ingestion_pipeline")
def ingest_pdf(file_bytes: bytes, file_name: str) -> dict:
    index = _get_index()

    # 1. SHA-256 hash ilə dublikat sənədi yoxla
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = index.query(
        vector=[0.001] * settings.EMBEDDING_DIM,
        top_k=1,
        filter={"file_hash": {"$eq": file_hash}},
    )
    if existing.get("matches"):
        return {
            "status": "skipped",
            "reason": "Bu sənəd artıq bazaya yüklənib.",
            "chunks_added": 0,
        }

    # 2. PDF-i səhifə-səhifə oxu və parçala
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    if len(doc) > settings.MAX_PDF_PAGES:
        raise ValueError(f"PDF maksimum {settings.MAX_PDF_PAGES} səhifə ola bilər.")

    records: list[dict] = []
    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text("text")
        for chunk in _chunk_text(page_text):
            records.append(
                {
                    "text": chunk,
                    "file_name": file_name,
                    "page_number": page_num,
                    "file_hash": file_hash,
                }
            )

    if not records:
        return {
            "status": "error",
            "reason": "PDF-dən oxuna bilən mətn tapılmadı (skan olunmuş şəkil ola bilər).",
            "chunks_added": 0,
        }

    # 3. Parçaları 20-lik qruplarla Gemini Embedding API-yə göndər
    vectors: list[dict] = []
    batch_size = 20
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        embed_res = ai_client.models.embed_content(
            model=settings.EMBEDDING_MODEL,
            contents=[item["text"] for item in batch],
            config=types.EmbedContentConfig(
                output_dimensionality=settings.EMBEDDING_DIM
            ),
        )
        for idx, embedding in enumerate(embed_res.embeddings):
            global_idx = start + idx
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_hash}_{global_idx}"))
            vectors.append(
                {
                    "id": point_id,
                    "values": embedding.values,
                    "metadata": batch[idx],
                }
            )

    # 4. Vektorları Pinecone-a yaz
    index.upsert(vectors=vectors)
    return {"status": "indexed", "chunks_added": len(vectors)}
