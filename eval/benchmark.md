# Retrieval comparison

BM25 fusion recovered all required excerpts for four more development questions than dense retrieval. The gains were the lost boot, referee deflection, continuing hold and VAR authority cases. All four methods missed H04, which describes a defective ball as a ball that bursts. Keep dense retrieval as the serving default until a larger independent set and live evaluation show a benefit.

| Ranking | Dev hit@5 | Dev complete | Holdout complete | Cold ms | Warm median ms | Warm p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 19/26 | 17/26 | 5/6 | 2608 | 3.62 | 4.56 |
| Dense + TF-IDF | 21/26 | 20/26 | 5/6 | 2527 | 3.60 | 4.28 |
| Dense + BM25 | 23/26 | 21/26 | 5/6 | 2588 | 3.59 | 4.34 |
| Cross-encoder | 23/26 | 20/26 | 5/6 | 2825 | 255.35 | 344.38 |

Complete means every required excerpt on its labeled page survived the five-passage, 1,500-token prompt budget. Counts matched pre-budget retrieval for these runs. Both fusion runs combine up to 20 results per list using reciprocal rank fusion with offset 20. BM25 uses k1 1.2 and b 0.75. The cross-encoder ranks up to 20 dense candidates.

The separate holdout contains six answerable questions and two out-of-scope prompts. It was drafted from indexed material before running the comparison and has not been independently graded. Avoid tuning on it. The development fixture includes 20 out-of-scope prompts. Only answerable cases count for retrieval quality.

Timings use the development split on a local arm64 Mac CPU with Python 3.11, PyTorch 2.15 and cached models. Each method ran in a fresh process. Cold includes loading the index, validating fixtures, model setup and first retrieval through context selection. It excludes interpreter startup, module imports and downloads. Warm values cover the next 45 searches including context selection. P95 uses nearest rank. One run per method cannot resolve sub-millisecond differences reliably.

This retrieval-only run measured excerpt coverage and timing. The local inference run below measures citation coverage and refusals across the same held-out questions.

## Reproduce

Run from the repository root after installing dependencies. The first run downloads the models. The embedding revision cached for this run was 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Reranking uses the revision in src/config.py.

```sh
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p .venv/eval
for mode in dense bm25 hybrid rerank; do
  python test_questions.py --retrieval "$mode" --output ".venv/eval/dev-$mode.json"
  python test_questions.py --holdout --retrieval "$mode" --output ".venv/eval/holdout-$mode.json"
done
```

## Additional development cases and local answer check

The 12 diagnostic prompts add 10 answerable questions and two outside the Laws. This brings the three fixtures to 66 questions. Keep the eight held-out prompts separate. The diagnostic questions are development examples authored from the index, without independent grading.

| Method | Original complete | Diagnostic complete |
| --- | ---: | ---: |
| Dense | 17/26 | 8/10 |
| BM25 fusion | 21/26 | 7/10 |
| Dense then rerank | 20/26 | 7/10 |
| BM25 fusion then rerank | 19/26 | 7/10 |

The combined method reranks the first 20 fused candidates. It recovered D03 (a defective ball at a throw-in) but lost D04 (permission to change the ball) relative to BM25. All four missed D02, which asks about a square pitch without naming the touchline or goal line. These results do not justify changing the serving default. Reproduce with the same environment as above.

```sh
for mode in dense bm25 rerank bm25-rerank; do
  python test_questions.py --diagnostic --retrieval "$mode" --output ".venv/eval/diagnostic-$mode.json"
done
python test_questions.py --retrieval bm25-rerank --output .venv/eval/dev-combined.json
```

A separate local experiment replayed the saved dense holdout contexts through Ollama llama3.1:8b (46e0c10c039e) using the generator prompt, JSON mode and temperature zero. The local adapter routed the request to the Ollama chat completions endpoint. This was a one-off experiment outside the Groq CLI.

Three of six in-scope answers passed the strict citation check (H02, H05, H06). H01 and H03 included extra sources. H04 lacked the expected defective-ball passage. The model refused H08 and answered H07 with a manufacturer name unsupported by its citation. No requests failed in this completed replay. Report out-of-scope answers separately from service or parsing errors. These counts do not measure semantic entailment, human-graded correctness or hosted model quality.

## Held-out comparison with local inference

The production generation and claim-review pipeline ran on the unchanged eight-question holdout using the bundled IFAB 2024/25 index and local Ollama `llama3.1:8b` (`46e0c10c039e`). Every method used the same five-passage, 1,500-token context budget and a fresh Python process. No hosted API was used.

Complete context means every labeled excerpt on its expected physical PDF page reached the model. The strict citation score requires an answer to cite all labeled excerpts and use only sources that contain those excerpts. This measures coverage against the benchmark labels. Semantic support and overall answer correctness require separate review. Out-of-scope refusals use the final `unsupported` status. API and parsing errors are counted separately.

| Retrieval | Complete context | Strict citations | Out-of-scope refusals | In-scope refusals | API / parse errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 5/6 | 2/6 | 2/2 | 3 | 0 / 0 |
| Dense + BM25 | 5/6 | 2/6 | 2/2 | 1 | 0 / 2 |
| Dense + cross-encoder | 5/6 | 1/6 | 1/2 | 4 | 1 / 1 |
| Dense + BM25 + cross-encoder | 5/6 | 1/6 | 1/2 | 4 | 1 / 1 |

| Retrieval | Cold ms | Warm median ms | Warm p95 ms |
| --- | ---: | ---: | ---: |
| Dense | 4608.5 | 82.3 | 108.9 |
| Dense + BM25 | 3673.7 | 82.5 | 351.5 |
| Dense + cross-encoder | 4274.0 | 379.8 | 615.5 |
| Dense + BM25 + cross-encoder | 4297.1 | 432.5 | 804.2 |

All methods missed the defective-ball passage (H04) before context selection. The context budget preserved every other answerable case's labeled evidence. Both reranking methods produced an incomplete Ollama response on H08, recorded as an API error. None of the four methods answered an out-of-scope question. Dense remains the serving default because the alternatives provided no held-out coverage gain in this run and reranking added retrieval time.

Latency covers retrieval and context selection. Cold adds index loading, fixture checks and model setup. Warm median and p95 cover the next seven cases. These timings exclude model generation and claim review. One run per method on a small fixture is insufficient for reliable tail-latency comparisons. The environment was an arm64 Mac with Python 3.11.16, PyTorch 2.15.0, FAISS CPU 1.16.1 and Sentence Transformers 6.3.0. The embedding and reranking revisions were the same as in the retrieval-only comparison.

To reproduce, start Ollama locally and install `llama3.1:8b`. Run from the repository root after installing the Python dependencies.

```sh
export REFBOT_PROVIDER=ollama OLLAMA_MODEL=llama3.1:8b
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
mkdir -p .venv/eval/holdout-local
for method in dense bm25 rerank bm25-rerank; do
  python test_questions.py --holdout --live --retrieval "$method" \
    --output ".venv/eval/holdout-local/$method.json"
done
```
