from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ingestion import ingest_pdf
from app.retrieval import record_user_feedback, stream_rag_response

app = FastAPI(title="VerifiedRAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)


class FeedbackRequest(BaseModel):
    trace_id: str
    is_positive: bool
    comment: str | None = None


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Yalnız PDF faylları qəbul olunur.")

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=400, detail="Fayl ölçüsü maksimum 10 MB ola bilər."
        )

    try:
        return ingest_pdf(file_bytes=file_bytes, file_name=file.filename)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Emal xətası: {err}") from err


@app.post("/api/ask/stream")
def ask_stream(payload: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        stream_rag_response(payload.question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/feedback")
def submit_feedback(payload: FeedbackRequest) -> dict:
    record_user_feedback(
        trace_id=payload.trace_id,
        is_positive=payload.is_positive,
        comment=payload.comment,
    )
    return {"status": "recorded"}
