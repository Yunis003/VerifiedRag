import hashlib
import re
import time
import uuid

import fitz
import numpy as np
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


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in raw if len(s.strip()) > 10]


def _semantic_chunk_text(
    text: str,
    breakpoint_percentile: float = 90.0,
    max_words_per_chunk: int = 350,
) -> list[str]:
    sentences = _split_sentences(text)
    if len(sentences) <= 3:
        return [" ".join(sentences)] if sentences else []

    windows: list[str] = []
    for i in range(len(sentences)):
        start = max(0, i - 1)
        end = min(len(sentences), i + 2)
        windows.append(" ".join(sentences[start:end]))

    all_embeddings: list[list[float]] = []
    for start in range(0, len(windows), 20):
        batch = windows[start : start + 20]
        res = ai_client.models.embed_content(
            model=settings.EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.EMBEDDING_DIM
            ),
        )
        all_embeddings.extend([e.values for e in res.embeddings])

    emb_matrix = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    normed = emb_matrix / np.clip(norms, 1e-10, None)

    cosine_similarities = np.sum(normed[:-1] * normed[1:], axis=1)
    distances = 1.0 - cosine_similarities
    threshold = float(np.percentile(distances, breakpoint_percentile))

    chunks: list[str] = []
    current_group: list[str] = [sentences[0]]
    current_word_count = len(sentences[0].split())

    for i, dist in enumerate(distances):
        next_sentence = sentences[i + 1]
        next_words = len(next_sentence.split())

        if (dist >= threshold and current_word_count >= 60) or (
            current_word_count + next_words > max_words_per_chunk
        ):
            chunks.append(" ".join(current_group))
            current_group = [next_sentence]
            current_word_count = next_words
        else:
            current_group.append(next_sentence)
            current_word_count += next_words

    if current_group:
        chunks.append(" ".join(current_group))

    return chunks


@observe(name="pdf_ingestion_pipeline")
def ingest_pdf(file_bytes: bytes, file_name: str) -> dict:
    index = _get_index()

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = index.query(
        vector=[0.001] * settings.EMBEDDING_DIM,
        top_k=1,
        filter={"file_hash": {"$eq": file_hash}},
    )
    if existing.get("matches"):
        return {
            "status": "skipped",
            "reason": "This document has already been indexed.",
            "chunks_added": 0,
        }

    doc = fitz.open(stream=file_bytes, filetype="pdf")
    if len(doc) > settings.MAX_PDF_PAGES:
        raise ValueError(f"PDF cannot exceed {settings.MAX_PDF_PAGES} pages.")

    records: list[dict] = []
    for page_num, page in enumerate(doc, start=1):
        page_text = page.get_text("text")
        for chunk in _semantic_chunk_text(page_text):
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
            "reason": "No readable text found in PDF.",
            "chunks_added": 0,
        }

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

    index.upsert(vectors=vectors)
    return {"status": "indexed", "chunks_added": len(vectors)}
