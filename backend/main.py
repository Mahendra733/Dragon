import json
import os
import re
from math import ceil
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import YouTubeTranscriptApiException

load_dotenv()

MAX_TRANSCRIPT_CHARACTERS = 200_000
CHUNK_CHARACTERS = 1_200
MAX_RETRIEVAL_DOCUMENTS = 3
CACHE_VERSION = 1
CACHE_DIRECTORY = Path(__file__).resolve().parent / "cache"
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


def load_cached_transcript(
    video_id: str,
) -> tuple[list[Document], str, bool] | None:
    cache_path = CACHE_DIRECTORY / f"{video_id}.json"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise HTTPException(
            status_code=500,
            detail="The saved transcript cache could not be read. Remove the backend/cache file and try again.",
        ) from error

    try:
        if (
            cached["version"] != CACHE_VERSION
            or cached["video_id"] != video_id
            or not isinstance(cached["documents"], list)
            or not cached["documents"]
        ):
            raise ValueError("Invalid cache metadata")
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
        is_generated = bool(cached["is_generated"])
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(
            status_code=500,
            detail="The saved transcript cache is invalid. Remove the backend/cache file and try again.",
        ) from error

    return documents, language, is_generated


def save_cached_transcript(
    video_id: str,
    documents: list[Document],
    language: str,
    is_generated: bool,
) -> None:
    cache_path = CACHE_DIRECTORY / f"{video_id}.json"
    cached = {
        "version": CACHE_VERSION,
        "video_id": video_id,
        "language": language,
        "is_generated": is_generated,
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
            detail="The transcript cache could not be saved. Check backend/cache permissions.",
        ) from error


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


def captions_to_documents(captions: Sequence[object]) -> list[Document]:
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
    cached_transcript = load_cached_transcript(video_id)
    if cached_transcript:
        documents, language, is_generated = cached_transcript
    else:
        try:
            available_transcripts = list(YouTubeTranscriptApi().list(video_id))
        except YouTubeTranscriptApiException as error:
            raise HTTPException(
                status_code=422,
                detail="Captions could not be loaded. The video may be unavailable, have no captions, or block transcript access.",
            ) from error

        if not available_transcripts:
            raise HTTPException(
                status_code=422,
                detail="This video does not have captions available to read.",
            )

        transcript = next(
            (
                item
                for item in available_transcripts
                if item.language_code.lower().startswith("en")
            ),
            available_transcripts[0],
        )
        try:
            fetched_transcript = transcript.fetch()
        except YouTubeTranscriptApiException as error:
            raise HTTPException(
                status_code=422,
                detail="Captions were found, but YouTube did not allow them to be retrieved.",
            ) from error

        documents = captions_to_documents(fetched_transcript.snippets)
        if not documents:
            raise HTTPException(
                status_code=422,
                detail="The captions for this video are empty.",
            )
        transcript_length = sum(len(document.page_content) for document in documents)
        if transcript_length > MAX_TRANSCRIPT_CHARACTERS:
            raise HTTPException(
                status_code=413,
                detail="This transcript is too long to process. Try a shorter video.",
            )

        language = transcript.language
        is_generated = transcript.is_generated
        save_cached_transcript(video_id, documents, language, is_generated)

    index = BM25Okapi([tokenize(document.page_content) for document in documents])
    session_id = str(uuid4())
    SESSIONS[session_id] = (video_id, index, documents)

    return {
        "session_id": session_id,
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "language": language,
        "is_generated": is_generated,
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
