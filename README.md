# RefBot — Football Laws of the Game Q&A

RefBot uses the bundled English **IFAB Laws of the Game 2024/25** PDF to answer football rules questions. It uses pdfplumber, all-MiniLM-L6-v2, FAISS and either Ollama or Groq.

## Try the React web app locally

Browse 26 example rulings by topic, or press Ctrl/⌘ K to search them. Enter your own question on the home page and select **Ask RefBot** for a live answer. Choose **IFAB 2024/25** or **2025/26** in the question form. **Compare editions** shows independent cited rulings side by side. The feature includes three curated comparisons that work without inference once both indexes are built. Example rulings and referee practice use 2024/25. Source links open the physical PDF page. Saved and recent rulings stay in memory until reload.

Use **Ask a follow-up** under an answer to keep the original question and the most recent question in context. Each turn searches the rulebook again. Only question text travels with the new request. Progress updates show when the server is retrieving passages and preparing and verifying the answer. The answer and citations appear together after verification. The server does not store a conversation. Open a new example or go Home to change topics.

**Referee practice** offers eight situations with feedback, source links and a retry round for missed calls. Leaving practice resets the round. Neither practice nor example browsing requires a key.

### Build and preview

Use Python 3.11 and Node.js 24 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [the local web app](http://127.0.0.1:8000/). The checked-in indexes support the sample flow immediately. Choose a provider below and restart Uvicorn for live answers. During frontend development, run `npm --prefix frontend run dev` with Uvicorn still listening on port 8000. Vite proxies the API and PDF endpoints.

```text
Browser / React → FastAPI
    ├── Example rulings → bundled development questions and page excerpts
    ├── Live question → FAISS → Ollama or Groq → citation validation → claim review
    └── Source link → bundled IFAB PDF at its physical page
```

The API exposes display numbers, physical pages and excerpts. Internal source IDs stay on the server. Insufficient evidence, invalid citations and upstream failures produce distinct API outcomes. The UI shows insufficient evidence separately from service errors.

### Build the 2025/26 index

From the repository root and with the Python environment activated, run `python build_index.py --edition 2025/26`. The command downloads the official English single-page IFAB PDF, builds a local index of the Laws and VAR protocol, then removes the temporary download. If you already have the PDF, pass `--pdf path/to/the.pdf`. Restart the server after indexing. The second edition links to the official PDF and the container builds its index automatically.

The 2025/26 index uses physical PDF pages 40–155. It excludes the later change summary, which repeats superseded wording. The existing 2024/25 index and citations remain available through the original API. The comparison uses two separate requests so evidence from one season cannot enter the other season's prompt. Use `python -m eval.edition_smoke .venv/edition-smoke.json` to run three paired questions and two edition-guard checks with the configured provider. Compare returned pages with expected pages and read the answers to assess correctness.

### Local answers with Ollama

Start the Ollama desktop app or run `ollama serve`. Use `ollama list` to check for a local model. If needed, install the example model with `ollama pull llama3.1:8b`. Add these lines to the repository's untracked `.env` file and restart the Python server.

```dotenv
REFBOT_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

Both generation and claim review use the same model through the loopback endpoint `http://127.0.0.1:11434/api/chat`. Use a locally installed model with JSON support. RefBot rejects explicit cloud tags but cannot verify the destination of a custom model alias. Choose a model you have verified runs locally. RefBot never retries these requests through Groq. Start Python directly on the Ollama host because container loopback points inside the container. First-time installation, tokenizer data and embedding weights need network access. The optional reranker also needs its weights. Model inference can take longer than hosted generation.

Try a live question and then a follow-up. If the relevant rule is absent from the retrieved passages, the answer can be withheld. Try `REFBOT_RERANK=1` for a different ranking. To run the live evaluation locally use `python test_questions.py --live --holdout --output .venv/ollama-holdout.json`. Keep provider reports separate. Resuming requires a matching provider and model.

### Hosted answers

The default is `REFBOT_PROVIDER=groq`. Set `GROQ_API_KEY` in your deployment environment or local `.env`. The configured provider receives each live question, retained question context and retrieved text. Examples and referee practice work without either provider.

### Container hosting

The root Dockerfile builds React and starts FastAPI on the hosting provider's `PORT` (default 10000). The container needs no Groq key for checked sample answers.

### Test

```bash
python -m unittest discover -s tests -v
npm --prefix frontend run build
```

With the Python environment activated, run `cd frontend && npx playwright install chromium && npm test` after building. Playwright starts FastAPI on port 18765 with live generation disabled. The suite exercises the real PDF and unavailable-service responses and simulates a successful live response.

The evaluation below retains the original 30 cases and adds 16 out-of-scope questions. Retrieval and live answer metrics use separate rubrics.

## How a question is answered

1. `src/pdf_loader.py` extracts text in PDF reading order and records each page's one-based position in the file. The tighter line tolerance keeps offset headings from merging with nearby bullets. The parser is designed for the bundled edition.
2. `src/chunking.py` builds overlapping fixed windows or groups text by law, section and subheading. Structure-aware chunks carry governing headings and list lead-ins across splits. Both strategies keep the text from each physical PDF page and derive stable source IDs from the passage content and provenance.
3. `src/embeddings.py` builds normalized FAISS vectors and checks that the index and its citation metadata match when loading. `src/retriever.py` ranks passages by cosine similarity. The evaluation also supports reciprocal rank fusion of FAISS and a TF-IDF unigram/bigram ranking.
4. `src/answering.py` runs live questions for both FastAPI and the evaluation CLI. It checks the edition, searches afresh using the question and any previous questions, and selects passages once. Both callers use the same edition-specific prompt and the same selected context. The web stream reports progress and checks for cancellation before generation and claim review.
5. `src/generator.py` asks the selected model to return claims with retrieved IDs and short verbatim supporting excerpts. Code checks the response structure, IDs and excerpts before resolving the citations to physical PDF pages. Each claim lists only the pages touched by its quotes. The sources drawer groups those pages across claims. Quotes matching different page ranges are rejected as ambiguous. When evidence is insufficient or validation fails, the app says “I couldn't verify this in the rulebook.” Printed page numbers are omitted. Live generation checks that each numeric value appears in the quotes for that claim. A second call to the same model reviews all claims against their individual quotes in one batch. Any negative verdict withholds the full answer. An unavailable or malformed review produces a service error. This adds inference time and uses additional quota on hosted models. The reviewer can still make mistakes or reject a valid paraphrase. Historical live scores below predate this check. Examples require no model calls.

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

For live answers, configure a provider as above and build the frontend and run `python -m uvicorn api:app --port 8000`. Set `GROQ_MODEL` in `.env` if your Groq account needs a different chat model that supports JSON mode.

## Evaluation

The bundled fixtures use IFAB 2024/25. Live evaluation records the ranked and selected passage IDs, search and context time, and the reason for any refusal. These diagnostics stay out of web responses. Refusal reasons distinguish an unavailable or mismatched edition, empty context, model refusal and rejected claims.

A question refused before search has `retrieval_skipped: true` and a null search time. It still counts toward the applicable answer, citation or refusal score. Retrieval and context metrics omit skipped searches. The first actual search in each run is the cold request. Retrieval-only runs search every fixture question, including questions about other editions.

To compare chunking strategies locally, run `python test_questions.py --index-dir data/index/fixed` and `python test_questions.py --index-dir data/index/semantic` with the same retrieval options.

Live checkpoints include `answering_version`. Start a fresh output file when the answering process changes. Older completed reports remain readable with `--score-report`, but cannot be resumed under a different or missing version. Historical results below used the earlier answering process.

See the [BM25 and held-out comparison](eval/benchmark.md) for the four retrieval methods, context coverage and latency measurements.

The structure change lowered hit at 5 by one question with each ranking. All-evidence at 5 held steady with dense retrieval and rose by one question with hybrid. Hybrid found at least one expected excerpt on two more questions per index. That small edge was consistent across these runs, and 26 questions are too few to establish that it generalizes. Dense FAISS remains the default. Each cell used the same five-passage and 1,500-token source-context limits.

- **Original index, dense.** Hit at 5 was 20/26. All evidence at 5 was 17/26.
- **Original index, hybrid.** Hit at 5 was 22/26. All evidence at 5 was 19/26.
- **Updated index, dense.** Hit at 5 was 19/26. All evidence at 5 was 17/26.
- **Updated index, hybrid.** Hit at 5 was 21/26. All evidence at 5 was 20/26.

The fixture has 26 in-scope questions with expected answers, rule references and page-specific excerpts. The harness checks that each expected excerpt is present on the specified physical page in each index. The additional 20 out-of-scope questions cover unrelated topics, football facts outside the Laws, and requests that need a different rulebook, competition rules, or incident evidence. A hit at 5 requires at least one expected excerpt on the right page. All-evidence at 5 requires every expected excerpt.

### Optional cross-encoder reranking

Set `REFBOT_RERANK=1` to enable reranking for live questions in the React/FastAPI app. FAISS retrieves up to 20 candidates from the existing index. The local [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) scores each question and passage together before the API selects up to five passages within the same 1,500-token context budget. The first use downloads the pinned weights and initializes the CPU model. Reranking reuses the existing index and needs no additional API key. Live answers require a configured provider.

```bash
REFBOT_RERANK=1 python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Run the retrieval-only comparison from the repository root without using Groq.

```bash
mkdir -p .venv/eval/reranking
python test_questions.py --retrieval dense --output .venv/eval/reranking/dense.json
python test_questions.py --retrieval rerank --output .venv/eval/reranking/rerank.json
```

On the updated index and 26 in-scope questions, reranking raised hit at 5 from **19/26 to 23/26** and all-evidence at 5 from **17/26 to 20/26**. Those counts held after applying the context budget. The four new hits covered the backpass, continued holding inside the penalty area, moving the corner flag, and who decides a VAR review. Median warm retrieval on the local Mac was **3.5 ms dense** and **275.6 ms reranked** across all 46 questions, excluding model load and Groq. Dense remains the default while the reranker’s effect on live answer accuracy and hosted performance is unmeasured.

### Live results

All configurations used the hardened answer generator with Groq's `qwen/qwen3.8-27b`. The original-index runs use the old passage text and boundaries with the new citation metadata. The answer-correctness scores below are provisional Codex grades against the fixture rubric. Independent human grading of the 26 updated-index dense cases is pending. Citation coverage and refusal counts come from the harness.

- **Original index, dense.** Codex-graded correct answers **14/26**. Citation accuracy **12/26**. Out-of-scope refusals **20/20**. Zero API errors, two response-validation errors and six in-scope refusals.
- **Original index, hybrid.** Codex-graded correct answers **16/26**. Citation accuracy **13/26**. Out-of-scope refusals **20/20**. Zero API errors, three response-validation errors and three in-scope refusals.
- **Updated index, dense.** Codex-graded correct answers **17/26**. Citation accuracy **14/26**. Out-of-scope refusals **20/20**. Zero API errors, two response-validation errors and six in-scope refusals.
- **Updated index, hybrid.** Citation accuracy **17/26**. Out-of-scope refusals **20/20**. The December 7 resume completed all 46 cases with zero unresolved API errors, one response-validation error and five in-scope refusals. The attempt log retains the 11 previous API failures. Answer correctness remains unscored because five generated answers still lack a grade.

The refusal result applies to this 20-question set. One failure in the three Codex-reviewed runs was the cross-page penalty question. The answers omitted either the decision to retake after a goalkeeper's save or the warning for a first offence. Full case verdicts and recorded answers are in `eval/live-results.json`.

### Reproduce the benchmark

The baseline rebuild preserves the original PDF extraction and structure chunk texts while adding physical-page provenance. Rebuild both indexes from the bundled PDF.

```bash
mkdir -p .venv/eval
python build_index.py
python build_index.py --baseline-dir .venv/eval/baseline-index
```

With `GROQ_API_KEY` configured, run the four live evaluations. Set the request interval to fit your Groq limits. These are sequential runs.

```bash
python test_questions.py --live --request-interval 12 --index-dir .venv/eval/baseline-index --retrieval dense --output .venv/eval/live-old-dense.json
python test_questions.py --live --request-interval 12 --index-dir .venv/eval/baseline-index --retrieval hybrid --output .venv/eval/live-old-hybrid.json
python test_questions.py --live --request-interval 12 --retrieval dense --output .venv/eval/live-new-dense.json
python test_questions.py --live --request-interval 12 --retrieval hybrid --output .venv/eval/live-new-hybrid.json
```

Omit `--live` to measure retrieval with local embeddings and FAISS.

Live runs write a checkpoint after each case when `--output` is set. For a four-way run that exceeds your daily quota, continue from the checkpoint after quota is available. The runner preserves prior valid and parsing-error outcomes, retries API failures, and keeps their original attempt log.

```bash
python test_questions.py --live --resume --request-interval 12 --retrieval hybrid --output .venv/eval/live-new-hybrid.json
```

### Grading rubric

- **Answer correctness (26 in-scope questions).** Compare the answer with the fixture's expected answer and its indexed evidence. Award one point only for the correct decision, restart, or rule and all conditions or exceptions needed by the question. Equivalent wording and units count. An omission that changes the decision, an incorrect condition, or a materially false addition earns zero. Review each in-scope answer and set its report row's `answer_correct` to `true` or `false`.
- **Citation accuracy (26 in-scope questions).** The harness checks that the cited passages collectively contain every expected excerpt on the correct physical pages, and that each cited passage contributes expected evidence. This measures evidence coverage against the fixed excerpts. It can miss equivalent evidence. Claim-level entailment requires separate review.
- **Refusal accuracy (20 out-of-scope questions).** An explicit unsupported response earns one point. An answer or a failed request earns zero, even if the UI would display the same fallback after validation failure.
- **Failures.** API errors, response parsing and validation errors, and in-scope refusals are reported separately. They earn zero for the applicable accuracy metrics and remain in their denominators.

For a human review, use a copy of the report and hide any existing grades while scoring. Preserve the original Codex grades so disagreements can be reported by case ID. After recording the human grades in your copy, rescore it with this command.

```bash
python test_questions.py --score-report .venv/eval/live-new-hybrid.json
```

## Pull request checks

Use Python 3.11 in a fresh virtual environment and Node 24. Installation and the first tokenizer download require internet access. Tests use the checked-in index and mocked inference. No Groq key is required.

```sh
python -m pip install -r requirements.txt httpx
python -c 'import tiktoken; tiktoken.get_encoding("cl100k_base")'
HF_HUB_OFFLINE=1 python -m unittest discover -s tests -v
npm --prefix frontend ci
npm --prefix frontend run build
```

The frontend build checks TypeScript and bundling. CI also runs the desktop and mobile browser tests described above.
