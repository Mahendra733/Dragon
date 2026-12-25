import json
import os
import re
import time
from dataclasses import dataclass
from math import ceil
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import httpx
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

load_dotenv()

MAX_TRANSCRIPT_CHARACTERS = 200_000
CHUNK_CHARACTERS = 1_200
MAX_RETRIEVAL_DOCUMENTS = 3
CACHE_VERSION = 2
CACHE_DIRECTORY = Path(__file__).resolve().parent / "cache"
SUPADATA_BASE_URL = "https://api.supadata.ai/v1"
SUPADATA_TIMEOUT_SECONDS = 30
SUPADATA_JOB_TIMEOUT_SECONDS = 90
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
QUERY_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "at", "be", "by", "did", "do",
        "does", "for", "from", "how", "i", "in", "is", "it", "me", "of",
        "on", "or", "that", "the", "this", "to", "was", "what", "when",
        "where", "which", "who", "why", "with",
    }
)
SESSIONS: dict[str, tuple[str, BM25Okapi, list[Document]]] = {}

app = FastAPI(title="YouTube Video Q&A")
frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin, "http://localhost:4173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class IngestRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=2000)


@dataclass(frozen=True)
class CaptionSegment:
    text: str
    start: float
    duration: float


def extract_video_id(url: str) -> str:
    try:
        parsed_url = urlsplit(url.strip())
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail="Enter a valid YouTube video, Shorts, or youtu.be link.",
        ) from error

    host = parsed_url.hostname
    video_id = None
    if parsed_url.scheme in {"http", "https"} and host:
        host = host.lower().removesuffix(".")
        if host in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
            if parsed_url.path == "/watch":
                video_id = parse_qs(parsed_url.query).get("v", [None])[0]
            else:
                path_parts = parsed_url.path.strip("/").split("/")
                if len(path_parts) == 2 and path_parts[0] in {
                    "shorts",
                    "embed",
                    "live",
                }:
                    video_id = path_parts[1]
        elif host in {"youtu.be", "www.youtu.be"}:
            path_parts = parsed_url.path.strip("/").split("/")
            if len(path_parts) == 1:
                video_id = path_parts[0]

    if not video_id or not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise HTTPException(
            status_code=400,
            detail="Enter a valid YouTube video, Shorts, or youtu.be link.",
        )
    return video_id


def format_timestamp(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02}:{minutes:02}:{seconds:02}"
    return f"{minutes:02}:{seconds:02}"


def tokenize(text: str) -> list[str]:
    return WORD_PATTERN.findall(text.casefold())


def retrieve_documents(
    question: str,
    documents: list[Document],
    index: BM25Okapi,
) -> list[Document]:
    tokens = tokenize(question)
    query_terms = set(tokens) - QUERY_STOPWORDS
    if not query_terms:
        return []

    scores = index.get_scores(tokens)
    matching_indices = [
        index
        for index, document in enumerate(documents)
        if query_terms.intersection(tokenize(document.page_content))
    ]
    ranked = sorted(
        matching_indices,
        key=lambda document_index: scores[document_index],
        reverse=True,
    )
    return [documents[index] for index in ranked[:MAX_RETRIEVAL_DOCUMENTS]]


def supadata_request(
    client: httpx.Client,
    path: str,
    *,
    params: dict[str, str] | None = None,
) -> tuple[httpx.Response, dict[str, object]]:
    try:
        response = client.get(f"{SUPADATA_BASE_URL}{path}", params=params)
    except httpx.TimeoutException as error:
        raise HTTPException(
            status_code=504,
            detail="Supadata timed out while retrieving captions. Please try again.",
        ) from error
    except httpx.RequestError as error:
        raise HTTPException(
            status_code=502,
            detail="Could not connect to the captions provider. Please try again.",
        ) from error

    try:
        payload = response.json()
    except ValueError as error:
        raise HTTPException(
            status_code=502,
            detail="The captions provider returned an invalid response.",
        ) from error

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=502,
            detail="The captions provider returned an invalid response.",
        )

    if response.status_code == 206:
        raise HTTPException(
            status_code=422,
            detail="The captions provider found no existing transcript for this video.",
        )
    if response.status_code in {401, 403}:
        raise HTTPException(
            status_code=503,
            detail="The Supadata API key is invalid or does not have access to transcripts.",
        )
    if response.status_code in {402, 429}:
        raise HTTPException(
            status_code=429,
            detail="The Supadata plan limit was reached. Check your account usage and plan.",
        )
    if response.is_error:
        raise HTTPException(
            status_code=502,
            detail=f"Supadata could not retrieve captions (HTTP {response.status_code}).",
        )

    return response, payload


def fetch_supadata_transcript(video_url: str) -> dict[str, object]:
    api_key = os.getenv("SUPADATA_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Set SUPADATA_API_KEY on the backend to load this video's captions.",
        )

    timeout = httpx.Timeout(SUPADATA_TIMEOUT_SECONDS)
    with httpx.Client(
        timeout=timeout,
        headers={"x-api-key": api_key},
    ) as client:
        response, payload = supadata_request(
            client,
            "/transcript",
            params={
                "url": video_url,
                "lang": "en",
                "mode": "native",
            },
        )
        if response.status_code != 202:
            return payload

        job_id = payload.get("jobId")
        if not isinstance(job_id, str) or not job_id:
            raise HTTPException(
                status_code=502,
                detail="The captions provider returned an invalid job response.",
            )

        deadline = time.monotonic() + SUPADATA_JOB_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            time.sleep(1)
            _, job = supadata_request(
                client,
                f"/transcript/{quote(job_id, safe='')}",
            )
            status = job.get("status")
            if status == "completed":
                return job
            if status == "failed":
                raise HTTPException(
                    status_code=502,
                    detail="The captions provider could not complete the transcript job.",
                )
            if status not in {"queued", "active"}:
                raise HTTPException(
                    status_code=502,
                    detail="The captions provider returned an unknown transcript job status.",
                )

    raise HTTPException(
        status_code=504,
        detail="Caption retrieval took too long. Please try again.",
    )


def supadata_payload_to_documents(payload: dict[str, object]) -> list[Document]:
    content = payload.get("content")
    if not isinstance(content, list):
        raise HTTPException(
            status_code=502,
            detail="The captions provider returned transcript data in an unsupported format.",
        )

    segments: list[CaptionSegment] = []
    try:
        for item in content:
            if not isinstance(item, dict):
                raise ValueError("Invalid transcript segment")
            text = item["text"]
            offset = float(item["offset"])
            duration = float(item["duration"])
            if not isinstance(text, str) or offset < 0 or duration < 0:
                raise ValueError("Invalid transcript segment")
            segments.append(
                CaptionSegment(
                    text=text,
                    start=offset / 1000,
                    duration=duration / 1000,
                )
            )
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=502,
            detail="The captions provider returned an invalid transcript segment.",
        ) from error

    documents = captions_to_documents(segments)
    if not documents:
        raise HTTPException(
            status_code=422,
            detail="The captions provider returned no readable captions.",
        )
    transcript_length = sum(len(document.page_content) for document in documents)
    if transcript_length > MAX_TRANSCRIPT_CHARACTERS:
        raise HTTPException(
            status_code=413,
            detail="This transcript is too long to process. Try a shorter video.",
        )
    return documents


def load_transcript_cache(
    video_id: str,
) -> tuple[list[Document], str] | None:
    cache_path = CACHE_DIRECTORY / f"{video_id}.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail="The local transcript cache could not be read.",
        ) from error

    try:
        if (
            cached["version"] != CACHE_VERSION
            or cached["video_id"] != video_id
            or not isinstance(cached["documents"], list)
            or not cached["documents"]
        ):
            return None
        documents = [
            Document(
                page_content=item["page_content"],
                metadata={
                    "start_seconds": float(item["start_seconds"]),
                    "end_seconds": float(item["end_seconds"]),
                },
            )
            for item in cached["documents"]
        ]
        language = str(cached["language"])
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail="The local transcript cache is invalid. Remove its file and retry.",
        ) from error

    return documents, language


def save_transcript_cache(
    video_id: str,
    documents: list[Document],
    language: str,
) -> None:
    cache_path = CACHE_DIRECTORY / f"{video_id}.json"
    cached = {
        "version": CACHE_VERSION,
        "video_id": video_id,
        "language": language,
        "documents": [
            {
                "page_content": document.page_content,
                "start_seconds": document.metadata["start_seconds"],
                "end_seconds": document.metadata["end_seconds"],
            }
            for document in documents
        ],
    }
    try:
        CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached), encoding="utf-8")
    except OSError as error:
        raise HTTPException(
            status_code=500,
            detail="The local transcript cache could not be saved.",
        ) from error


def load_video_transcript(video_id: str) -> tuple[list[Document], str]:
    cached = load_transcript_cache(video_id)
    if cached:
        return cached

    video_url = f"https://www.youtube.com/watch?v={video_id}"
    payload = fetch_supadata_transcript(video_url)
    documents = supadata_payload_to_documents(payload)
    language_code = payload.get("lang")
    language_code = language_code if isinstance(language_code, str) else "en"
    language = "English" if language_code.casefold().startswith("en") else language_code
    save_transcript_cache(video_id, documents, language)
    return documents, language


def response_to_text(content: object) -> str:
    if isinstance(content, str):
        if content.strip():
            return content
    elif isinstance(content, list):
        text_blocks = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
            and block["text"].strip()
        ]
        if text_blocks:
            return "\n".join(text_blocks)

    raise HTTPException(
        status_code=502,
        detail="Gemini returned an answer in an unsupported format.",
    )


def gemini_http_exception(error: GoogleGenerativeAIError, action: str) -> HTTPException:
    cause: BaseException | None = error
    while cause is not None:
        if getattr(cause, "code", None) == 429:
            message = str(getattr(cause, "message", cause))
            retry_match = re.search(r"retry in\s+([\d.]+)\s*s", message, re.IGNORECASE)
            retry_seconds = ceil(float(retry_match.group(1))) if retry_match else None
            detail = f"Gemini's rate limit was reached while trying to {action}."
            if retry_seconds is not None:
                detail += f" Please retry in about {retry_seconds} seconds."
            detail += " Check your Gemini API quota at https://aistudio.google.com/rate-limit."
            return HTTPException(
                status_code=429,
                detail=detail,
                headers=(
                    {"Retry-After": str(retry_seconds)}
                    if retry_seconds is not None
                    else None
                ),
            )
        cause = cause.__cause__ or cause.__context__

    return HTTPException(
        status_code=502,
        detail=f"Gemini could not {action}. Please try again.",
    )


def captions_to_documents(captions: Sequence[CaptionSegment]) -> list[Document]:
    documents: list[Document] = []
    lines: list[str] = []
    chunk_start = 0.0
    chunk_end = 0.0
    character_count = 0

    for caption in captions:
        text = str(caption.text).replace("\n", " ").strip()
        if not text:
            continue

        line = f"[{format_timestamp(caption.start)}] {text}"
        if lines and character_count + len(line) > CHUNK_CHARACTERS:
            documents.append(
                Document(
                    page_content="\n".join(lines),
                    metadata={"start_seconds": chunk_start, "end_seconds": chunk_end},
                )
            )
            lines = []
            character_count = 0

        if not lines:
            chunk_start = float(caption.start)
        lines.append(line)
        character_count += len(line) + 1
        chunk_end = float(caption.start) + float(caption.duration)

    if lines:
        documents.append(
            Document(
                page_content="\n".join(lines),
                metadata={"start_seconds": chunk_start, "end_seconds": chunk_end},
            )
        )
    return documents


def require_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Add GEMINI_API_KEY to the backend environment.",
        )
    return api_key


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/ingest")
def ingest_video(request: IngestRequest) -> dict[str, object]:
    video_id = extract_video_id(request.url)
    documents, language = load_video_transcript(video_id)
    index = BM25Okapi([tokenize(document.page_content) for document in documents])
    session_id = str(uuid4())
    SESSIONS[session_id] = (video_id, index, documents)

    return {
        "session_id": session_id,
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "language": language,
        "chunk_count": len(documents),
    }


@app.post("/api/ask")
def ask_question(request: AskRequest) -> dict[str, object]:
    session = SESSIONS.get(request.session_id)
    if not session:
        raise HTTPException(
            status_code=404,
            detail="This video session has expired. Load the video again to continue.",
        )

    video_id, index, all_documents = session
    api_key = require_api_key()
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.2,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Answer the question using only the provided YouTube transcript excerpts. "
                "If the transcript does not contain the answer, say that you could not find it "
                "in the video. Keep the answer clear and concise. Do not invent timestamps.\n\n"
                "Transcript excerpts:\n{context}",
            ),
            ("human", "{input}"),
        ]
    )
    try:
        documents = retrieve_documents(request.question, all_documents, index)
        context = "\n\n".join(document.page_content for document in documents)
        response = llm.invoke(
            prompt.format_messages(context=context, input=request.question)
        )
    except GoogleGenerativeAIError as error:
        raise gemini_http_exception(error, "answer this question") from error
    answer = response_to_text(response.content)

    sources = [
        {
            "timestamp": format_timestamp(document.metadata["start_seconds"]),
            "url": (
                f"https://www.youtube.com/watch?v={video_id}"
                f"&t={int(document.metadata['start_seconds'])}s"
            ),
        }
        for document in documents
    ]
    return {"answer": answer, "sources": sources}
