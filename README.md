# RefBot — Football Laws of the Game Q&A

RefBot uses the bundled English **IFAB Laws of the Game 2024/25** PDF to answer questions in Streamlit. It uses pdfplumber, all-MiniLM-L6-v2, FAISS and Groq's `qwen/qwen3.8-27b`.

## How a question is answered

1. `src/pdf_loader.py` extracts text in PDF reading order and records each page's one-based position in the file. The tighter line tolerance keeps offset headings from merging with nearby bullets. The parser is designed for the bundled edition.
2. `src/chunking.py` builds overlapping fixed windows or groups text by law, section and subheading. Structure-aware chunks carry governing headings and list lead-ins across splits. Both strategies keep the text from each physical PDF page and derive stable source IDs from the passage content and provenance.
3. `src/embeddings.py` builds normalized FAISS vectors and checks that the index and its citation metadata match when loading. `src/retriever.py` ranks passages by cosine similarity. The evaluation also supports reciprocal rank fusion of FAISS and a TF-IDF unigram/bigram ranking.
4. `src/generator.py` asks Groq to return claims with retrieved IDs and short verbatim supporting excerpts. Code checks the response structure, IDs and excerpts before resolving the citations to physical PDF pages. The sources drawer shows the cited passages, grouped by page. When evidence is insufficient or validation fails, the app says “I couldn't verify this in the rulebook.” Printed page numbers are omitted. Excerpt validation verifies that the words occur in the source. Whether the excerpt supports the claim still requires judgment.

## Setup and index rebuild

Run from the repository root with Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python build_index.py
python -m unittest discover -s tests -v
```

The builder uses `data/laws_of_the_game.pdf` and writes both FAISS indexes under `data/index/`. Rebuild if the app reports old or mismatched citation metadata. If native embedding threads crash on macOS, set `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false` in the shell before building, evaluating or starting the app.

For live answers, copy `.env.example` to `.env`, set `GROQ_API_KEY`, and run `streamlit run app.py`. Set `GROQ_MODEL` in `.env` if your Groq account needs a different chat model that supports JSON mode.

## Reproduce the retrieval evaluation

`eval/questions.json` contains 26 in-scope questions with expected answers, rule references and short page-specific excerpts, plus four out-of-scope questions. The harness checks that each expected excerpt exists on its specified physical page in the selected index. Both rankings send at most five passages and 1,500 tokens of serialized source context. A hit means the top five contained at least one expected excerpt on the right page. The stricter measure requires every expected excerpt.

```bash
mkdir -p .venv/eval
python build_index.py --baseline-dir .venv/eval/baseline-index
python test_questions.py --index-dir .venv/eval/baseline-index --output .venv/eval/baseline-dense.json
python test_questions.py --retrieval dense --output .venv/eval/updated-dense.json
python test_questions.py --retrieval hybrid --output .venv/eval/updated-hybrid.json
```

The baseline rebuild preserves the original PDF extraction and structure chunk texts while adding physical-page provenance. Results below used real local embeddings and FAISS with the bundled PDF.

- Original structure, dense. Hit at 5 was **20/26 (76.9%)**. All evidence at 5 was **17/26 (65.4%)**.
- Updated structure, dense. Hit at 5 was **19/26 (73.1%)**. All evidence at 5 was **17/26 (65.4%)**.
- Updated structure, keyword + FAISS. Hit at 5 was **21/26 (80.8%)**. All evidence at 5 was **20/26 (76.9%)**.

Dense remains the app default. Hybrid improved retrieval on the updated structure index in this small set. It still missed evidence on the accidental loss of a boot, a goalkeeper handling a backpass, when a goal kick becomes live, moving the corner flagpost, and who makes the final decision in a VAR review. It found only part of the evidence for the cross-page penalty retake question.

## Run and grade live answers

With `GROQ_API_KEY` configured, run the same three rankings through Groq.

```bash
python test_questions.py --live --index-dir .venv/eval/baseline-index --output .venv/eval/live-baseline.json
python test_questions.py --live --retrieval dense --output .venv/eval/live-dense.json
python test_questions.py --live --retrieval hybrid --output .venv/eval/live-hybrid.json
```

For each report, grade every in-scope row whose status is `answered`. Set `answer_correct` to `true` only if the answer covers the expected rule, conditions and exceptions without a material error. Set it to `false` otherwise. Then rescore the report.

```bash
python test_questions.py --score-report .venv/eval/live-hybrid.json
```

Answer correctness and citation accuracy use the 26 in-scope questions as the denominator. Citation accuracy requires the cited passages to collectively cover all expected excerpts on the correct physical pages, with each cited passage contributing expected evidence. This fixture-based check can mark an equivalent passage as a miss. Refusal accuracy counts explicit unsupported responses on the four out-of-scope questions. API and response validation failures are counted separately and receive no credit. In-scope refusals are also reported.

Live answer, citation and refusal accuracy remain unmeasured because no Groq key was available for this run. Automated tests use mocked model responses for repeatability.
