"""Juge LLM indépendant du générateur (correctif v5, 2026-11-25).

Re-juge les réponses DÉJÀ générées et stockées dans
embedding_model_comparison_<corpus>.json (aucune nouvelle génération), avec un
juge différent du générateur : RAG_JUDGE_MODEL (par défaut qwen/qwen3.8-27b,
sur Groq). Le contexte donné au juge est recalculé exactement comme lors de la
génération dans compare_embedding_models : les 3 premiers passages de la
recherche dense (similarity_search_with_bounded_relevance, k=10, results[:3]).

Sortie : e2e_juge_independant_<corpus>.json (moyennes par modèle + détail par
question). Reprise possible : les questions déjà jugées ne sont pas refaites.
Usage : ..\\venv\\Scripts\\python.exe rejuger_juge_independant.py chifaa
"""
import json
import os
import sys
import time

corpus = sys.argv[1] if len(sys.argv) > 1 else "chifaa"
os.environ.setdefault("RAG_JUDGE_MODEL", "qwen/qwen3.8-27b")
sys.argv = [sys.argv[0], "--corpus", corpus]
import appllm_directml as A  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
src = json.load(open(os.path.join(ROOT, f"embedding_model_comparison_{corpus}.json"), encoding="utf-8"))
out_path = os.path.join(ROOT, f"e2e_juge_independant_{corpus}.json")
out = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {
    "corpus": corpus, "judge_model": os.environ["RAG_JUDGE_MODEL"], "generator": "openai/gpt-oss-120b",
    "context": "dense top-3 (identique à la génération)", "per_model": {}}
questions = {str(q["index"]): q["question"] for q in src["question_details"]}
K_RETRIEVAL = getattr(A, "TOP_K_RETRIEVAL", 10)
K_FINAL = getattr(A, "TOP_K_FINAL", 3)

for label, rows in src["per_model_details"].items():
    cfg = A.EMBEDDING_CORPORA[corpus][label]
    db, _emb = A._load_chroma_for_model(label, cfg)
    done = out["per_model"].setdefault(label, {"details": {}})["details"]
    t0 = time.time()
    for r in rows:
        qi = str(r["index"])
        if qi in done or not r.get("generated_answer"):
            continue
        q = questions.get(qi)
        res = A.similarity_search_with_bounded_relevance(db, q, k=K_RETRIEVAL)
        context = "\n\n".join(d.page_content for d, _ in res[:K_FINAL])
        j = A.evaluate_with_llm_judge(q, r["generated_answer"], context)
        done[qi] = j
        print(f"[{label}] {qi} {'ok' if j else 'sans jugement'}", flush=True)
        if len(done) % 10 == 0:
            json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    vals = [v for v in done.values() if v]
    summ = {k: (sum(v[k] for v in vals) / len(vals) if vals else None)
            for k in ("groundedness", "faithfulness", "answer_relevance", "hallucination_rate")}
    summ["n_juges"] = len(vals)
    summ["n_sans_jugement"] = sum(1 for v in done.values() if not v)
    out["per_model"][label]["moyennes"] = summ
    out["per_model"][label]["duree_s"] = round(time.time() - t0)
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"✅ {label} : {summ}")
print("✅ terminé ->", out_path)
