import json
from collections.abc import Generator
from pathlib import Path

from google import genai
from google.genai import types
from langfuse import Langfuse
from langfuse.decorators import langfuse_context, observe
from pinecone import Pinecone

from app.config import settings

ai_client = genai.Client(api_key=settings.GEMINI_API_KEY)
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
langfuse_client = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_HOST,
)

PROMPT_PATH = Path(__file__).parent / "prompts" / "rag_system.md"
FALLBACK_SYSTEM_PROMPT = PROMPT_PATH.read_text(encoding="utf-8")


def _get_system_prompt() -> str:
    try:
        prompt_obj = langfuse_client.get_prompt(
            "verified-rag-qa",
            label="production",
            fallback=FALLBACK_SYSTEM_PROMPT,
        )
        return prompt_obj.compile()
    except Exception:
        return FALLBACK_SYSTEM_PROMPT


@observe(name="pinecone_vector_search")
def _retrieve_context(question: str) -> list[dict]:
    if not pc.has_index(settings.PINECONE_INDEX_NAME):
        return []

    embed_res = ai_client.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=question,
        config=types.EmbedContentConfig(output_dimensionality=settings.EMBEDDING_DIM),
    )
    query_vector = embed_res.embeddings[0].values

    index = pc.Index(settings.PINECONE_INDEX_NAME)
    search_res = index.query(
        vector=query_vector,
        top_k=4,
        include_metadata=True,
    )

    return [
        match["metadata"]
        for match in search_res.get("matches", [])
        if match.get("score", 0) >= 0.45 and match.get("metadata")
    ]


@observe(name="rag_stream_pipeline")
def stream_rag_response(question: str) -> Generator[str, None, None]:
    try:
        chunks = _retrieve_context(question)
        trace_id = langfuse_context.get_current_trace_id()

        if not chunks:
            fallback = "No relevant information was found in the uploaded documents for this question."
            yield f"data: {json.dumps({'type': 'token', 'content': fallback}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'metadata', 'trace_id': trace_id, 'citations': []}, ensure_ascii=False)}\n\n"
            return

        context_blocks: list[str] = []
        citations: list[dict] = []
        seen_sources: set[tuple[str, int]] = set()

        for item in chunks:
            fname = item["file_name"]
            page = int(item["page_number"])
            text = item["text"]
            context_blocks.append(f"[Source: {fname}, Page: {page}]\n{text}")

            if (fname, page) not in seen_sources:
                seen_sources.add((fname, page))
                citations.append(
                    {
                        "file_name": fname,
                        "page_number": page,
                        "snippet": text[:160].strip() + "...",
                    }
                )

        joined_context = "\n\n---\n\n".join(context_blocks)
        prompt = f"<context>\n{joined_context}\n</context>\n\n<question>\n{question}\n</question>"

        response_stream = ai_client.models.generate_content_stream(
            model=settings.LLM_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_get_system_prompt(),
                temperature=0.2,
            ),
        )

        for chunk in response_stream:
            if chunk.text:
                payload = json.dumps(
                    {"type": "token", "content": chunk.text}, ensure_ascii=False
                )
                yield f"data: {payload}\n\n"

        meta_payload = json.dumps(
            {"type": "metadata", "trace_id": trace_id, "citations": citations},
            ensure_ascii=False,
        )
        yield f"data: {meta_payload}\n\n"

    except Exception as exc:
        err_payload = json.dumps(
            {"type": "error", "message": str(exc)}, ensure_ascii=False
        )
        yield f"data: {err_payload}\n\n"


def record_user_feedback(
    trace_id: str, is_positive: bool, comment: str | None = None
) -> None:
    langfuse_client.score(
        trace_id=trace_id,
        name="user-feedback",
        value=1 if is_positive else 0,
        comment=comment,
    )
