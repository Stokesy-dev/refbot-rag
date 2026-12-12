"""Evaluate RefBot against the bundled IFAB 2024/25 question set."""

import argparse
import hashlib
import math
import statistics
import json
import time
from collections import Counter
from functools import partial
from pathlib import Path

import httpx
from groq import Groq

from src.chunking import normalize_excerpt
from src.config import (
    GROQ_API_KEY, GROQ_MODEL, RERANK_CANDIDATES, RERANK_MODEL, RERANK_REVISION, SEMANTIC_INDEX_DIR, TOP_K,
)
from src.embeddings import get_embedding_model, load_index
from src.generator import generate_answer, select_context
from src.retriever import BM25Ranker, KeywordRanker, get_reranker, retrieve


QUESTIONS_PATH = Path(__file__).parent / "eval" / "questions.json"


def evidence_matches(case, passages):
    spans = [
        (passage["id"], span["page_number"], normalize_excerpt(span["text"]))
        for passage in passages for span in passage["spans"]
    ]
    return {
        (item["rule"], item["page"], excerpt): {
            source_id for source_id, page, text in spans
            if page == item["page"] and normalize_excerpt(excerpt) in text
        }
        for item in case["evidence"] for excerpt in item["excerpts"]
    }


def check_fixture(cases, metadata, *, holdout=False, diagnostic=False):
    counts = Counter(bool(case["evidence"]) for case in cases)
    expected = {True: 6, False: 2} if holdout else {True: 26, False: 20}
    if diagnostic:
        expected = {True: 10, False: 2}
    if counts != expected or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Unexpected fixture counts or duplicate case IDs.")
    missing = [
        (case["id"], rule, page, excerpt)
        for case in cases
        for (rule, page, excerpt), ids in evidence_matches(case, metadata).items()
        if not ids
    ]
    if missing:
        details = "\n".join(f"{i} ({rule}, physical page {page}): {excerpt}"
                            for i, rule, page, excerpt in missing)
        raise ValueError(f"Expected evidence missing from the index:\n{details}")


def request_pacer(interval):
    next_request = 0.0

    def before_request(request):
        nonlocal next_request
        delay = next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        next_request = time.monotonic() + interval

    return before_request


def evaluate(cases, search, *, live=False, answerer=None, request_interval=0, on_result=None):
    if live and answerer is None and request_interval:
        hooks = {"request": [request_pacer(request_interval)]}
        with httpx.Client(event_hooks=hooks, timeout=30) as transport:
            client = Groq(api_key=GROQ_API_KEY, http_client=transport, timeout=30)
            return _evaluate(cases, search, live, partial(generate_answer, client=client), on_result)
    return _evaluate(cases, search, live, answerer or generate_answer, on_result)


def _evaluate(cases, search, live, answerer, on_result):
    rows = []
    for case in cases:
        started = time.perf_counter()
        hits = search(case["question"])
        context = select_context(hits)
        elapsed_ms = (time.perf_counter() - started) * 1000
        matches = evidence_matches(case, hits)
        selected = evidence_matches(case, context)
        row = {
            **case,
            "search_context_ms": elapsed_ms,
            "context_complete": all(selected.values()) if selected else None,
            "hit_at_5": any(matches.values()) if matches else None,
            "all_evidence_at_5": all(matches.values()) if matches else None,
            "retrieved_ids": [hit["id"] for hit in hits],
            "context_ids": [hit["id"] for hit in context],
        }
        if live:
            answer = answerer(case["question"], context)
            cited_matches = evidence_matches(case, answer.sources)
            relevant_ids = set().union(*cited_matches.values())
            cited_ids = {source["id"] for source in answer.sources}
            row.update(
                status=answer.status, answer=answer.text, answer_correct=None,
                citations=list(answer.sources),
                citation_correct=(answer.status == "answered" and
                                  all(cited_matches.values()) and cited_ids == relevant_ids)
                if matches else None,
            )
        if not rows:
            row["first_request"] = True
        rows.append(row)
        if on_result is not None:
            on_result(row)
    return rows


def summarize(rows):
    covered = [row for row in rows if row["evidence"]]
    outside = [row for row in rows if not row["evidence"]]
    result = {}

    def rate(name, rows, key, expected=True):
        result[name] = {"correct": sum(row[key] == expected for row in rows), "total": len(rows)}

    rate(f"retrieval_hit_at_{TOP_K}", covered, "hit_at_5")
    rate(f"all_evidence_at_{TOP_K}", covered, "all_evidence_at_5")
    if all("context_complete" in row for row in rows):
        rate("context_complete", covered, "context_complete")
        warm = sorted(row["search_context_ms"] for row in rows if not row.get("first_request"))
        if warm:
            result["warm_ms"] = {"n": len(warm), "p50": statistics.median(warm),
                                 "p95": warm[math.ceil(0.95 * len(warm)) - 1]}
    if "status" not in rows[0]:
        return result

    rate("citation_accuracy", covered, "citation_correct")
    rate("refusal_accuracy", outside, "status", "unsupported")
    result["out_of_scope_answers"] = sum(row["status"] == "answered" for row in outside)
    answered = [row for row in covered if row["status"] == "answered"]
    if all(type(row["answer_correct"]) is bool for row in answered):
        result["answer_correctness"] = {
            "correct": sum(row["answer_correct"] for row in answered), "total": len(covered)
        }
    else:
        result["answer_correctness"] = None
        result["answers_pending_review"] = sum(
            type(row["answer_correct"]) is not bool for row in answered
        )
    statuses = Counter(row["status"] for row in rows)
    for status in ("api_error", "parse_error"):
        result[status] = statuses[status]
    result["in_scope_refusals"] = sum(row["status"] == "unsupported" for row in covered)
    return result



def report_identity(index_dir, retrieval, live, fixture=QUESTIONS_PATH):
    identity = {
        "mode": "live" if live else "retrieval-only",
        "model": GROQ_MODEL if live else None,
        "index_sha256": hashlib.sha256((index_dir / "index.faiss").read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "retrieval": retrieval,
    }
    if live:
        identity["verification"] = "claim-quotes-v1"
    if retrieval in ("rerank", "bm25-rerank"):
        identity["reranker"] = {
            "model": RERANK_MODEL, "revision": RERANK_REVISION, "candidates": RERANK_CANDIDATES,
        }
    return identity


def write_report(path, identity, cases, rows, api_error_attempts):
    ordered = [rows[case["id"]] for case in cases if case["id"] in rows]
    report = {
        **identity,
        "summary": summarize(ordered) if len(ordered) == len(cases) else None,
        "api_error_attempts": api_error_attempts,
        "pending_ids": [case["id"] for case in cases if case["id"] not in rows],
        "results": ordered,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=SEMANTIC_INDEX_DIR)
    parser.add_argument("--retrieval", choices=["dense", "hybrid", "bm25", "rerank", "bm25-rerank"], default="dense")
    splits = parser.add_mutually_exclusive_group()
    splits.add_argument("--diagnostic", action="store_true", help="Run the extra development cases.")
    splits.add_argument("--holdout", action="store_true", help="Use the separate evaluation split.")
    parser.add_argument("--live", action="store_true", help="Call Groq for live answers.")
    parser.add_argument("--request-interval", type=float, default=0,
                        help="Minimum seconds between Groq requests during a live run.")
    parser.add_argument("--output", type=Path, help="Write a JSON report with per-question results.")
    parser.add_argument("--resume", action="store_true", help="Retry API failures and pending cases in the live output.")
    parser.add_argument("--score-report", type=Path, help="Score a complete live report after answer review.")
    args = parser.parse_args()
    if not math.isfinite(args.request_interval) or args.request_interval < 0:
        parser.error("--request-interval must be finite and nonnegative")
    if args.resume and (not args.live or not args.output or not args.output.is_file()):
        parser.error("--resume requires --live and an existing --output report")
    if args.score_report:
        report = json.loads(args.score_report.read_text(encoding="utf-8"))
        if report.get("pending_ids"):
            parser.error("The report has pending cases. Complete the live run before scoring.")
        print(json.dumps(summarize(report["results"]), indent=2))
        return
    if args.live and (not GROQ_API_KEY or GROQ_API_KEY.startswith("your_")):
        parser.error("--live requires GROQ_API_KEY in the environment or .env")

    fixture = QUESTIONS_PATH.with_name("holdout.json") if args.holdout else QUESTIONS_PATH
    if args.diagnostic:
        fixture = QUESTIONS_PATH.with_name("diagnostic.json")
    cases = json.loads(fixture.read_text(encoding="utf-8"))
    started = time.perf_counter()
    index, metadata = load_index(args.index_dir)
    check_fixture(cases, metadata, holdout=args.holdout, diagnostic=args.diagnostic)
    identity = report_identity(args.index_dir, args.retrieval, args.live, fixture)
    rows = {}
    api_error_attempts = {}
    if args.resume:
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in identity.items()):
            parser.error("The report must match the fixture, model, index and retrieval mode.")
        rows = {row["id"]: row for row in report["results"]}
        api_error_attempts = report["api_error_attempts"]

    def save_row(row):
        row_id = row["id"]
        if row.get("first_request"):
            row["cold_ms"] = setup_ms + row["search_context_ms"]
        rows[row_id] = row
        if row.get("status") == "api_error":
            api_error_attempts.setdefault(row_id, []).append(row["answer"])
        if args.output and args.live:
            write_report(args.output, identity, cases, rows, api_error_attempts)

    remaining = [case for case in cases if case["id"] not in rows or rows[case["id"]]["status"] == "api_error"]
    if remaining:
        model = get_embedding_model()
        lexical = {"hybrid": KeywordRanker, "bm25": BM25Ranker, "bm25-rerank": BM25Ranker}.get(args.retrieval)
        keywords = lexical(metadata) if lexical else None
        reranker = get_reranker() if args.retrieval in ("rerank", "bm25-rerank") else None
        setup_ms = (time.perf_counter() - started) * 1000
        evaluate(remaining, lambda query: retrieve(
            query, index, metadata, model, keywords=keywords, reranker=reranker,
        ),
                 live=args.live, request_interval=args.request_interval, on_result=save_row)
    summary = summarize(list(rows.values()))
    print(json.dumps(summary, indent=2))
    if args.output and not args.live:
        write_report(args.output, identity, cases, rows, api_error_attempts)


if __name__ == "__main__":
    main()
