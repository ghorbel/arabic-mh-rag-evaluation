# Arabic mental-health RAG: four embedding models, two knowledge sources, test leakage

Code, prompts, annotations and per-question results for the article
**“Comparing Four Embedding Models for Arabic Mental-Health RAG: Retrieval Quality and Test Leakage”**
(submitted to *Expert Systems with Applications*).

The system is a **research prototype for access to mental-health information**. It is not a medical device,
does not provide diagnosis or therapy, and must not be used for crisis care.

## What is in this repository

| Folder | Content |
|---|---|
| `src/appllm_directml.py` | Application and evaluation script: crisis safeguard, dense retrieval (ChromaDB), hybrid reranker (cosine, Arabic cross-encoder, BERTScore; weights 1/3 each), generation with `openai/gpt-oss-120b` on Groq, LLM judge, all evaluation commands |
| `src/indexing/` | Index construction (OCR of the PDF books with Tesseract, chunking 800/150, one ChromaDB index per encoder) and rebuilding of identical PDF indices |
| `src/evaluation/` | Independent judge (`qwen/qwen3.8-27b`), re-scoring of the pooled human evaluation (Colab script used for Tables 5–7), leakage exclusion |
| `src/annotation/` | Preparation and merging of the blinded annotation files |
| `src/revision_v10/` | Pilot validation of the judge (60 answers) and OCR error measurement (CER/WER) |
| `src/revision_v11/` | Annotation statistics, stricter leakage filter, same-prompt experiment, second annotator |
| `prompts/` | Generation prompt, no-retrieval prompt and judge prompt (Arabic) |
| `data/` | Test question titles, passage-level relevance grades of both annotators, reranker weights, crisis-detector check items |
| `results/` | Per-question and aggregated results behind the tables of the article |

## What is *not* in this repository, and why

* **API keys.** Keys are read from a `.env` file (see `.env.example`), which is excluded by `.gitignore`.
* **The PDF books.** They are copyrighted. Appendix A of the article lists them.
* **The Shifaa consultations and the vector indices.** The consultations are public
  ([Shifaa Arabic Mental Health Consultations](https://huggingface.co/datasets/Ahmed-Selem/Shifaa_Arabic_Mental_Health_Consultations));
  they are not anonymised (answers address users by first name or pseudonym), so we do not redistribute their text or
  any file that contains it. Passages are identified by stable keys (`Q001|C…`), and the indices can be rebuilt locally
  with `src/indexing/`.

## Reproducing the results

1. Python 3.10 or 3.11; `pip install -r requirements.txt`; install Tesseract OCR (Arabic) and Poppler for indexing.
2. Copy `.env.example` to `.env` and add your Groq key.
3. Build the indices (`src/indexing/`), then run the evaluation commands of `src/appllm_directml.py`
   (always with `--corpus chifaa` or `--corpus pdf`).
4. Tables 5–7 (pooled human evaluation) are recomputed from the logged top-10 lists with
   `src/evaluation/colab2_eval_humaine.py` (Google Colab, GPU); the logged lists contain passage texts and are
   therefore available on request only.
5. The analyses added in revision v11 are reproduced with `src/revision_v11/analyses_v11.py`.

Random seed: 42 for all statistical analyses (bootstrap, permutations, sampling of the validation answers and OCR pages).

## Results files (`results/`)

| File | Article |
|---|---|
| `pooled_human_eval_metrics.json` | Tables 5–7 (all systems, three conditions, paired tests with Holm correction) |
| `annotation_stats_and_strict_leak_v11.json` | Section 5.1 (agreement with bootstrap intervals, stricter leakage filter) and Appendix G |
| `per_question_ndcg5_shifaa_dense_bm25_rrf.json` | Per-question nDCG@5 on Shifaa (reference, title filter, strict filter) |
| `independent_judge_shifaa_scores.json` | Table 9 (per-question scores of the independent judge) |
| `judge_validation_pilot_60.json`, `judge_validation_pilot_sample_and_grades.json` | Section 5.2 (pilot validation of the judge) |
| `answers_with_without_retrieval_*.json` | Table 10 (per-question BERTScore F1) |
| `ocr_error_11_pages.json` | Section 5.6 (OCR error) |
| `same_prompt_control_*.json` | Section 5.3 (application prompt with and without passages) |

## Licence

Code: MIT (see `LICENSE`). Annotations and results: CC BY 4.0. The Shifaa data and the books remain under their own terms.

## Citation

If you use this material, please cite the article (reference to be added after publication).
