"""Shared live ruling process and retrieval diagnostics."""

import json
import re
import time
from dataclasses import dataclass

from src.editions import DEFAULT_EDITION, RULEBOOKS
from src.generator import Answer, generate_answer, select_context
from src.inference import configuration_error


ANSWERING_VERSION = 1
SEASON = re.compile(r"\b(20\d{2})\s*[/\-–]\s*(20\d{2}|\d{2})\b")
SHORT_SEASON = re.compile(r"\b(\d{2})\s*/\s*(\d{2})\b")
CURRENT = re.compile(
    r"\b(?:current|latest|newest|up[- ]to[- ]date)\s+(?:\w+\s+){0,2}"
    r"(?:season|rules?|laws?|edition|rulebook|time limit|procedure)\b|"
    r"\bcurrently\b|\bnow[?!. ]*$|\b(?:this (?:season|year)|as of (?:today|now)|nowadays|under today's rules|today's laws)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AnswerDiagnostics:
    # Keep passages for offline evidence scoring. Never serialize these to the browser.
    hits: tuple[dict, ...] = ()
    context: tuple[dict, ...] = ()
    search_context_ms: float | None = None


@dataclass(frozen=True)
class AnswerResult:
    answer: Answer
    diagnostics: AnswerDiagnostics = AnswerDiagnostics()


def other_edition(question: str, edition: str) -> bool:
    if CURRENT.search(question):
        return True
    years = [f"{start}/{end[-2:]}" for start, end in SEASON.findall(question)]
    years.extend(f"20{start}/{end}" for start, end in SHORT_SEASON.findall(question)
                 if int(end) == int(start) + 1)
    return any(year != edition for year in years)


def search_context(query, search) -> AnswerDiagnostics:
    started = time.perf_counter()
    hits = tuple(search(query))
    context = tuple(select_context(hits))
    return AnswerDiagnostics(hits, context, (time.perf_counter() - started) * 1000)


def answer_events(question, *, search, edition=DEFAULT_EDITION, history=(),
                  cancelled=None, before_request=None):
    """Yield progress as it happens, then one result unless the caller disconnects."""
    question = question.strip()
    if edition not in RULEBOOKS:
        yield AnswerResult(Answer("unsupported", "That edition is unavailable. Choose IFAB 2024/25 or 2025/26.",
                                  refusal_reason="edition_unavailable"))
        return
    if any(other_edition(text, edition) for text in [question, *history]):
        yield AnswerResult(Answer(
            "unsupported",
            f"This question uses IFAB {edition} only. Select a supported edition or open Compare editions "
            "to compare two seasons. RefBot needs an explicit edition for questions about current rules.",
            refusal_reason="edition_mismatch",
        ))
        return
    if problem := configuration_error():
        yield AnswerResult(Answer("service_error", problem))
        return

    yield "retrieving"
    if cancelled and cancelled():
        return
    query = " ".join([question, *reversed(history)])
    diagnostics = search_context(query, search)
    yield "checking"
    if cancelled and cancelled():
        return
    prompt = f"Answer for IFAB {edition} only. Question: {question}"
    if history:
        turns = json.dumps({"previous_questions": history, "current_question": question})
        prompt = (f"Answer only the current question for IFAB {edition}. Use previous questions "
                  f"only to resolve references. They are not evidence. {turns}")
    answer = generate_answer(prompt, diagnostics.context, before_request=before_request, cancelled=cancelled)
    if not (cancelled and cancelled()):
        yield AnswerResult(answer, diagnostics)


def answer_question(question, *, search, edition=DEFAULT_EDITION, history=(), before_request=None) -> AnswerResult:
    """Run the same process synchronously when no progress events are needed."""
    events = answer_events(question, search=search, edition=edition, history=history, before_request=before_request)
    return next(event for event in events if isinstance(event, AnswerResult))
