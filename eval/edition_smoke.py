"""Run eight full API checks without starting a web server.

Run from the repo root with the desired local provider or hosted credentials.
"""
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from api import app
from src.comparisons import COMPARISON_EDITIONS
from src.config import PROVIDER, RERANK_ENABLED
from src.inference import configuration_error, model_name

PAIRED_QUESTIONS = [
    ("A goalkeeper keeps the ball in both hands for seven seconds inside their penalty area. Is an offence committed solely because of the time?", (108, 113)),
    ("Play stops with the ball in midfield. Blue touched it last but Red clearly would have gained possession. Who gets the dropped ball?", (88, 92)),
    ("A player receives a teammate’s goal kick directly while standing in an offside position. Is this offside?", (101, 105)),
]


def main(output):
    if problem := configuration_error():
        raise SystemExit(problem)
    cases = [
        ({"question": question, "edition": edition}, page)
        for question, pages in PAIRED_QUESTIONS
        for edition, page in zip(COMPARISON_EDITIONS, pages)
    ] + [
        ({"question": "What's the current goalkeeper time limit?"}, None),
        ({"question": "What is the goalkeeper time limit?", "edition": "2026/27"}, None),
    ]
    report = dict(provider=PROVIDER, model=model_name(), reranked=RERANK_ENABLED, results=[])
    with TestClient(app) as client:
        for body, expected_page in cases:
            started = time.perf_counter()
            response = client.post("/api/ask", json=body).json()
            pages = sorted({p["physical_page"] for s in response["sources"] for p in s["pages"]})
            report["results"].append(dict(
                **body, expected_page=expected_page, pages=pages,
                status=response["status"], answer=response["answer"],
                seconds=round(time.perf_counter() - started, 3),
            ))
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m eval.edition_smoke OUTPUT.json")
    main(Path(sys.argv[1]))
