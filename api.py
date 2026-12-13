"""HTTP interface for the existing RefBot retrieval and citation pipeline."""

import json
import logging
import re
from threading import Event
from typing import Annotated
from functools import lru_cache

from anyio import create_task_group
from starlette.types import Receive, Scope, Send

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import config
from src.inference import configuration_error
from src.embeddings import get_embedding_model, load_index
from src.generator import UNVERIFIED, Answer, generate_answer, parse_answer
from src.retriever import get_reranker, retrieve


EDITION = "IFAB 2024/25"
DIST = config.ROOT_DIR / "frontend" / "dist"
LOG = logging.getLogger(__name__)
SEASON = re.compile(r"\b(20\d{2})\s*[/\-–]\s*(20\d{2}|\d{2})\b")
CURRENT = re.compile(
    r"\b(?:current|latest|newest|up[- ]to[- ]date)\s+(?:\w+\s+){0,2}"
    r"(?:season|rules?|laws?|edition|rulebook)\b|"
    r"\bcurrently\b|\bnow[?!. ]*$|\b(?:this (?:season|year)|as of (?:today|now)|nowadays|under today's rules|today's laws)\b",
    re.IGNORECASE,
)
app = FastAPI(title="RefBot", version="1.0.0")


QuestionText = Annotated[str, Field(min_length=1, max_length=600, pattern=r"\S")]


class Question(BaseModel):
    question: QuestionText
    history: list[QuestionText] = Field(default_factory=list, max_length=2)


@lru_cache(maxsize=1)
def rulebook_index():
    return load_index(config.SEMANTIC_INDEX_DIR)


@lru_cache(maxsize=1)
def embedder():
    return get_embedding_model()


def response_data(answer: Answer, *, mode: str):
    # Passage IDs stay internal. The UI only receives validated page spans.
    return {
        "edition": EDITION,
        "mode": mode,
        "status": answer.status,
        "answer": answer.text,
        "sources": [
            {
                "number": number,
                "law": source["law"],
                "section": source["section"],
                "pages": [
                    {"physical_page": span["page_number"], "excerpt": span["text"],
                     "pdf_url": f"/api/rulebook.pdf#page={span['page_number']}"}
                    for span in source["spans"]
                ],
            }
            for number, source in enumerate(answer.sources, 1)
        ],
    }


def service_error(message: str, status_code=503, *, mode="live"):
    return JSONResponse(response_data(Answer("service_error", message), mode=mode),
                        status_code=status_code)


def other_edition(question: str) -> bool:
    return bool(CURRENT.search(question)) or any(
        (start, end[-2:]) != ("2024", "25") for start, end in SEASON.findall(question)
    )


def ask_events(body: Question, stopped: Event | None = None):
    question = body.question.strip()
    if other_edition(question) or any(map(other_edition, body.history)):
        yield 200, Answer(
            "unsupported",
            "RefBot covers IFAB 2024/25 only. For a current or different season, consult that edition of the Laws.",
        )
        return
    if problem := configuration_error():
        yield 503, Answer("service_error", problem)
        return
    yield "retrieving"
    if stopped is not None and stopped.is_set():
        return
    try:
        index, passages = rulebook_index()
        search_options = {"reranker": get_reranker()} if config.RERANK_ENABLED else {}
        search_text = question
        prompt = f"Answer for {EDITION} only. Question: {question}"
        if body.history:
            search_text = " ".join([question, *reversed(body.history)])
            turns = json.dumps({"previous_questions": body.history, "current_question": question})
            prompt = (f"Answer only the current question for {EDITION}. Use previous questions "
                      f"only to resolve references. They are not evidence. {turns}")
        retrieved = retrieve(search_text, index, passages, embedder(), **search_options)
        yield "checking"
        if stopped is None:
            answer = generate_answer(prompt, retrieved)
        else:
            if stopped.is_set():
                return
            answer = generate_answer(prompt, retrieved, cancelled=stopped.is_set)
            if stopped.is_set():
                return
    except Exception:
        if stopped is not None and stopped.is_set():
            return
        LOG.exception("RefBot retrieval or generation failed")
        yield 503, Answer("service_error", "The rulebook service is unavailable. Please try again.")
        return
    if answer.status == "parse_error":
        yield 502, Answer("service_error", "The answer did not pass citation validation. Please try again.")
    elif answer.status == "api_error":
        message = (answer.text if config.PROVIDER == "ollama"
                   else "The answer service is unavailable. Please try again.")
        yield 503, Answer("service_error", message)
    else:
        yield 200, answer


@app.post("/api/ask")
def ask(body: Question):
    for event in ask_events(body):
        if isinstance(event, tuple):
            status, answer = event
            return JSONResponse(response_data(answer, mode="live"), status_code=status)


class AnswerStream(StreamingResponse):
    def __init__(self, body: Question):
        self.stopped = Event()
        super().__init__(self.lines(body), media_type="application/x-ndjson",
                         headers={"Cache-Control": "no-store, no-transform",
                                  "X-Accel-Buffering": "no"})

    def lines(self, body: Question):
        for event in ask_events(body, self.stopped):
            if self.stopped.is_set():
                return
            if isinstance(event, tuple):
                _, answer = event
                data = {"type": "result", "result": response_data(answer, mode="live")}
            else:
                data = {"type": "progress", "stage": event}
            yield json.dumps(data, ensure_ascii=False) + "\n"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Watch the connection even when the server only reports failed sends
        # after the next chunk. A model call can run for many seconds.
        async with create_task_group() as tasks:
            async def watch():
                await self.listen_for_disconnect(receive)
                self.stopped.set()
                tasks.cancel_scope.cancel()

            tasks.start_soon(watch)
            try:
                await self.stream_response(send)
            except OSError:
                pass
            finally:
                self.stopped.set()
                tasks.cancel_scope.cancel()


@app.post("/api/ask/stream")
def ask_stream(body: Question):
    return AnswerStream(body)


@app.get("/api/samples")
def samples():
    cards = []
    try:
        _, passages = rulebook_index()
        indexed = {passage["id"]: passage for passage in passages}
        examples = [
            (
                "Can a goal be scored directly from a throw-in?",
                "A goal cannot be scored directly from a throw-in. If it goes into the opponents’ goal, play restarts with a goal kick.",
                "src-01ed2a5749d3bcc29bc7",
                ["A goal cannot be scored directly from a throw-in"],
            ),
            (
                "Can attempting to play a nearby ball be an offside offence?",
                "Yes. For a player already in an offside position at their team-mate’s play or touch, clearly attempting to play a nearby ball can be an offence if that action impacts an opponent.",
                "src-88ddb6cae200b40ff297",
                ["A player in an offside position at the moment the ball is played",
                 "clearly attempting to play a ball which is close when this action impacts"],
            ),
        ]
        for question, text, source_id, quotes in examples:
            answer = parse_answer(json.dumps({
                "status": "answered",
                "claims": [{"text": text, "citations": [{"id": source_id, "quote": quote} for quote in quotes]}],
            }), [indexed[source_id]])
            if answer.status != "answered":
                raise ValueError("Sample citation could not be validated")
            cards.append({"question": question, **response_data(answer, mode="sample")})
    except (ValueError, KeyError, OSError):
        LOG.exception("RefBot sample citation data is unavailable")
        return service_error("The sample sources could not be loaded.", mode="sample")
    cards.append({
        "question": "What’s the recipe for stadium nachos?",
        **response_data(Answer("unsupported", UNVERIFIED), mode="sample"),
    })
    return cards


@app.get("/api/rulebook.pdf")
def rulebook():
    return FileResponse(config.PDF_PATH, media_type="application/pdf",
                        filename="IFAB-Laws-of-the-Game-2024-25.pdf", content_disposition_type="inline")


if (DIST / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="web-assets")


@app.get("/", include_in_schema=False)
def web():
    entry = DIST / "index.html"
    if entry.is_file():
        return FileResponse(entry, media_type="text/html")
    return {"message": "Build the frontend with npm run build, or start Vite for development."}
