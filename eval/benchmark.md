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

Citation support and refusal accuracy were **unmeasured** for this comparison. No live key was configured. Retrieval alone cannot establish either. For a live run add the live flag and use separate output files. Review each claim against its cited text separately from automated excerpt coverage. Count unsupported answers on out-of-scope questions separately from service failures.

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
