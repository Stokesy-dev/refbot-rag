"""Evaluate RefBot against the bundled IFAB 2024/25 question set."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.chunking import normalize_excerpt
from src.config import GROQ_API_KEY, GROQ_MODEL, SEMANTIC_INDEX_DIR, TOP_K
from src.embeddings import get_embedding_model, load_index
from src.generator import generate_answer, select_context
from src.retriever import KeywordRanker, retrieve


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


def check_fixture(cases, metadata):
    if len(cases) != 30 or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Expected 30 unique evaluation cases.")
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


def evaluate(cases, search, *, live=False, answerer=generate_answer):
    rows = []
    for case in cases:
        hits = search(case["question"])
        matches = evidence_matches(case, hits)
        context = select_context(hits)
        row = {
            **case,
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
        rows.append(row)
    return rows


def summarize(rows):
    covered = [row for row in rows if row["evidence"]]
    outside = [row for row in rows if not row["evidence"]]
    result = {}

    def rate(name, rows, key, expected=True):
        result[name] = {"correct": sum(row[key] == expected for row in rows), "total": len(rows)}

    rate(f"retrieval_hit_at_{TOP_K}", covered, "hit_at_5")
    rate(f"all_evidence_at_{TOP_K}", covered, "all_evidence_at_5")
    if "status" not in rows[0]:
        return result

    rate("citation_accuracy", covered, "citation_correct")
    rate("refusal_accuracy", outside, "status", "unsupported")
    answered = [row for row in covered if row["status"] == "answered"]
    if all(type(row["answer_correct"]) is bool for row in answered):
        result["answer_correctness"] = {
            "correct": sum(row["answer_correct"] for row in answered), "total": len(covered)
        }
    else:
        result["answer_correctness"] = None
        result["answers_pending_human_grade"] = sum(
            type(row["answer_correct"]) is not bool for row in answered
        )
    statuses = Counter(row["status"] for row in rows)
    for status in ("api_error", "parse_error"):
        result[status] = statuses[status]
    result["in_scope_refusals"] = sum(row["status"] == "unsupported" for row in covered)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-dir", type=Path, default=SEMANTIC_INDEX_DIR)
    parser.add_argument("--retrieval", choices=["dense", "hybrid"], default="dense")
    parser.add_argument("--live", action="store_true", help="Call Groq for live answers.")
    parser.add_argument("--output", type=Path, help="Write a JSON report with per-question results.")
    parser.add_argument("--score-report", type=Path, help="Score a live report after human grading.")
    args = parser.parse_args()
    if args.score_report:
        report = json.loads(args.score_report.read_text(encoding="utf-8"))
        summary = summarize(report["results"])
        print(json.dumps(summary, indent=2))
        return
    if args.live and (not GROQ_API_KEY or GROQ_API_KEY.startswith("your_")):
        parser.error("--live requires GROQ_API_KEY in the environment or .env")
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    index, metadata = load_index(args.index_dir)
    check_fixture(cases, metadata)
    model = get_embedding_model()
    keywords = KeywordRanker(metadata) if args.retrieval == "hybrid" else None
    rows = evaluate(cases, lambda query: retrieve(query, index, metadata, model, keywords=keywords),
                    live=args.live)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.output:
        report = {"mode": "live" if args.live else "retrieval-only", "model": GROQ_MODEL if args.live else None,
                  "index": str(args.index_dir), "retrieval": args.retrieval, "summary": summary, "results": rows}
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
