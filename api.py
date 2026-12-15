"""HTTP interface for the existing RefBot retrieval and citation pipeline."""

import json
import logging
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
from src.answering import AnswerResult, answer_events
from src.chunking import normalize_excerpt
from src.comparisons import COMPARISONS, COMPARISON_EDITIONS
from src.editions import DEFAULT_EDITION, RULEBOOKS
from src.embeddings import get_embedding_model, load_index
from src.generator import UNVERIFIED, Answer, parse_answer
from src.retriever import get_reranker, retrieve


DIST = config.ROOT_DIR / "frontend" / "dist"
LOG = logging.getLogger(__name__)
app = FastAPI(title="RefBot", version="1.0.0")


QuestionText = Annotated[str, Field(min_length=1, max_length=600, pattern=r"\S")]


class Question(BaseModel):
    question: QuestionText
    edition: Annotated[str, Field(max_length=12)] = DEFAULT_EDITION
    history: list[QuestionText] = Field(default_factory=list, max_length=2)


@lru_cache(maxsize=len(RULEBOOKS))
def rulebook_index(edition=DEFAULT_EDITION):
    index, chunks = load_index(RULEBOOKS[edition][0])
    legacy_edition = DEFAULT_EDITION if edition == DEFAULT_EDITION else None
    if any(chunk.get("edition", legacy_edition) != edition for chunk in chunks):
        raise ValueError(f"Index passage edition does not match {edition}")
    return index, [{**chunk, "edition": edition} for chunk in chunks]


@lru_cache(maxsize=1)
def embedder():
    return get_embedding_model()


def response_data(answer: Answer, *, mode: str, edition: str = DEFAULT_EDITION):
    source_url = RULEBOOKS.get(edition, (None, ""))[1]
    # Passage IDs stay internal. The UI only receives validated page spans.
    return {
        "edition": f"IFAB {edition}",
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
                     "pdf_url": f"{source_url}#page={span['page_number']}"}
                    for span in source["spans"]
                ],
            }
            for number, source in enumerate(answer.sources, 1)
        ],
    }


def service_error(message: str, status_code=503, *, mode="live"):
    return JSONResponse(response_data(Answer("service_error", message), mode=mode),
                        status_code=status_code)


def ask_events(body: Question, stopped: Event | None = None):
    def search(query):
        index, passages = rulebook_index(body.edition)
        options = {"reranker": get_reranker()} if config.RERANK_ENABLED else {}
        return retrieve(query, index, passages, embedder(), **options)

    try:
        for event in answer_events(body.question, edition=body.edition, history=body.history,
                                   search=search, cancelled=stopped.is_set if stopped else None):
            if isinstance(event, AnswerResult):
                yield http_answer(event.answer)
            else:
                yield event
    except Exception:
        if stopped is not None and stopped.is_set():
            return
        LOG.exception("RefBot retrieval or generation failed")
        yield 503, Answer("service_error", "The rulebook service is unavailable. Please try again.")


def http_answer(answer: Answer):
    if answer.status == "service_error":
        return 503, answer
    elif answer.status == "parse_error":
        return 502, Answer("service_error", "The answer did not pass citation validation. Please try again.")
    elif answer.status == "api_error":
        message = (answer.text if config.PROVIDER == "ollama"
                   else "The answer service is unavailable. Please try again.")
        return 503, Answer("service_error", message)
    else:
        return 200, answer


@app.post("/api/ask")
def ask(body: Question):
    for event in ask_events(body):
        if isinstance(event, tuple):
            status, answer = event
            return JSONResponse(response_data(answer, mode="live", edition=body.edition), status_code=status)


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
                data = {"type": "result", "result": response_data(answer, mode="live", edition=body.edition)}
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


@app.get("/api/comparisons")
def comparisons():
    indexes = {}
    for edition in COMPARISON_EDITIONS:
        try:
            _, indexes[edition] = rulebook_index(edition)
        except (OSError, ValueError):
            LOG.warning("Comparison index unavailable for %s", edition)
            indexes[edition] = []
    cards = []
    for key, question, entries in COMPARISONS:
        rulings = []
        for edition, (text, page, quote) in zip(COMPARISON_EDITIONS, entries):
            matches = [
                (source, span) for source in indexes[edition] for span in source["spans"]
                if span["page_number"] == page and normalize_excerpt(quote) in normalize_excerpt(span["text"])
            ]
            if matches:
                source, span = min(matches, key=lambda match: len(match[1]["text"]))
                answer = Answer("answered", text, (dict(source, spans=[span]),))
            else:
                answer = Answer("service_error", "The supporting passage is unavailable for this edition.")
            rulings.append(response_data(answer, mode="sample", edition=edition))
        cards.append({"id": key, "question": question, "rulings": rulings})
    return cards


@app.get("/api/samples")
def samples():
    cards = []
    try:
        _, passages = rulebook_index(DEFAULT_EDITION)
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
