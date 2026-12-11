"""Évaluation humaine poolée, version 2 (CHIFAA avec exclusion, puis PDF).

Ne modifie pas appllm_directml.py. Reprend pooled_evaluate() à l'identique
(copie du code, mêmes fonctions du module : features, hybrid, ablations, BM25,
_pooled_ir avec correctif dedup, statistiques, tableaux), avec :
  (1) CHIFAA : retrait, dans les listes classées (Dense de chaque modèle, BM25),
      de la consultation d'origine de chaque question — même règle que
      pooled_evaluate_exclusion.py (lignes source|row des 4 anciennes bases
      contenant le préfixe de 60 caractères, textes de ces lignes, préfixe) ;
      ET retrait de ces mêmes passages des qrels de la question (IDCG, rappel,
      MAP ne contiennent plus la consultation d'origine) ;
  (2) RRF fusionné sur l'identité du passage (_pooled_content_key) au lieu du
      chunk_id, qui n'est pas unique dans les bases (ex. 4 857 valeurs pour
      197 780 passages CHIFAA, 3 981 pour 20 120 passages PDF) ;
  (4) enregistrement, par question, des listes classées (clés de contenu) de
      chaque modèle|méthode et de BM25, et des lignes de métriques.
Aucune exclusion des quasi-doublons : l'analyse préalable n'a pas montré de
règle simple qui les sépare des passages pertinents légitimes.
PDF : (2) et (4) seulement (pas d'exclusion), index BASEPDF_v2.

Sorties (fichiers nouveaux) :
  pooled_results/chifaa/evaluation_humaine_poolee_exclusion_v2.json
  pooled_results/chifaa/tableaux_evaluation_humaine_chifaa_exclusion_v2.xlsx
  pooled_results/chifaa/ranked_lists_exclusion_v2.json
  pooled_results/chifaa/qrels_exclusion_v2.json (qrels après retrait)
  pooled_results/pdf/evaluation_humaine_poolee_pdf_v2.json
  pooled_results/pdf/tableaux_evaluation_humaine_pdf_v2.xlsx
  pooled_results/pdf/ranked_lists_pdf_v2.json
"""
import hashlib
import json
import os
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
os.environ["RAG_PDF_INDEX_ROOT"] = r"C:\projetbasepdf\BASEPDF_v2"   # n'affecte que les index PDF
PR = os.path.join(ROOT, "pooled_results")
EXTRA = 30


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def protected_files():
    out = []
    for c in ("chifaa", "pdf"):
        d = os.path.join(PR, c)
        for f in os.listdir(d):
            p = os.path.join(d, f)
            if os.path.isfile(p):
                out.append(p)
    return out


def main():
    before = {p: sha256(p) for p in protected_files()}
    print(f"{len(before)} fichiers existants enregistrés (SHA-256)", flush=True)

    sys.argv = ["appllm_directml.py", "--corpus", "chifaa", "--pooled-evaluate"]
    import appllm_directml as A
    import pooled_evaluate_exclusion as X   # build_exclusions, is_excluded, norm (aucun calcul à l'import)
    import numpy as np

    # (2) RRF sur l'identité du passage
    def compute_rrf_by_content(*ranked_lists, k=A.RRF_K):
        scores, lookup, order = {}, {}, []
        for ranked in ranked_lists:
            seen = set()
            r = 0
            for chunk in ranked:
                key = A._pooled_content_key(chunk.get("content"))
                if key in seen:
                    continue
                seen.add(key)
                r += 1
                if key not in scores:
                    scores[key] = 0.0
                    order.append(key)
                    lookup[key] = chunk
                scores[key] += 1.0 / (k + r)
        ids = sorted(order, key=lambda x: scores[x], reverse=True)
        return [{**lookup[x], "rrf_score": scores[x]} for x in ids]
    A.compute_rrf = compute_rrf_by_content

    orig_sim = A.similarity_search_with_bounded_relevance
    orig_bm25 = A.bm25_search
    state = {"excl": {}, "removed": {"dense": 0, "bm25": 0, "short_lists": 0}}

    def sim(db, query_text, k):
        ex = state["excl"].get(X.norm(query_text))
        if ex is None:
            return orig_sim(db, query_text, k)
        fetch = k + EXTRA
        while True:
            res = orig_sim(db, query_text, fetch)
            kept = [(d, s) for d, s in res if not X.is_excluded(ex, d.page_content, d.metadata)]
            if len(kept) >= k or len(res) < fetch:
                break
            fetch += 100
        state["removed"]["dense"] += len(res) - len(kept)
        state["removed"]["short_lists"] += len(kept) < k
        return kept[:k]

    def bm25(query, k=A.TOP_K_RETRIEVAL, db=None, corpus_key="default"):
        ex = state["excl"].get(X.norm(query))
        if ex is None:
            return orig_bm25(query, k=k, db=db, corpus_key=corpus_key)
        fetch = k + EXTRA
        while True:
            res = orig_bm25(query, k=fetch, db=db, corpus_key=corpus_key)
            kept = [c for c in res if not X.is_excluded(ex, c.get("content"), c)]
            if len(kept) >= k or len(res) < fetch:
                break
            fetch += 100
        state["removed"]["bm25"] += len(res) - len(kept)
        state["removed"]["short_lists"] += len(kept) < k
        return kept[:k]

    def evaluate(corpus, qrels, pool, out_tmp, k=5, depth=10):
        """Copie de appllm_directml.pooled_evaluate + enregistrement des listes."""
        models = A._pooled_corpus_models(corpus)
        weights = dict(A.FINAL_SCORE_WEIGHTS_V2)
        keyed = lambda lst: [A._pooled_content_key(c["content"]) for c in lst]
        per_query, ranked_keys = {}, {}
        logits_all = {}
        bm25_rows, bm25_ranked = {}, {}
        for mi, (label, cfg) in enumerate(models.items()):
            db, emb = A._load_chroma_for_model(label, cfg)
            logits_all[label] = []
            for qid, item in pool.items():
                qrel = qrels.get(qid)
                if not qrel:
                    continue
                query = item["question"]
                results = sim(db, query, depth)
                if not results:
                    continue
                dense = [{"content": d.page_content, "chunk_id": d.metadata.get("chunk_id")} for d, _ in results]
                feats = A.compute_chunk_features_v2(query, results, embedding_function=emb)
                logits_all[label].extend(f["cross_encoder_logit"] for f in feats)
                rank = {
                    "dense": dense,
                    "hybrid": A.combine_scores_v2(feats, weights),
                    **{name: A.combine_scores_v2(feats, w) for name, w in A.ABLATION_WEIGHTS.items()},
                }
                if mi == 0:
                    bm = bm25(query, k=depth, db=db, corpus_key=f"pooled_{corpus}")
                    bm25_ranked[qid] = bm
                    if bm:
                        bm25_rows[qid] = A._pooled_ir(keyed(bm), qrel, k)
                        ranked_keys.setdefault("BM25|bm25", {})[qid] = keyed(bm)
                bm = bm25_ranked.get(qid) or []
                if bm:
                    rank["rrf"] = A.compute_rrf(bm, dense, k=A.RRF_K)
                for method, lst in rank.items():
                    per_query.setdefault(f"{label}|{method}", {})[qid] = A._pooled_ir(keyed(lst), qrel, k)
                    ranked_keys.setdefault(f"{label}|{method}", {})[qid] = keyed(lst)
            print(f"  {label} : {len(per_query.get(label + '|dense', {}))} questions évaluées", flush=True)
        per_query["BM25|bm25"] = bm25_rows
        metrics = (f"precision@{k}", f"recall@{k}", "mrr", "map", f"ndcg@{k}")
        macro = {}
        for key, rows in per_query.items():
            macro[key] = {m: (float(np.mean([r[m] for r in rows.values() if r[m] is not None]))
                              if any(r[m] is not None for r in rows.values()) else None)
                          for m in metrics + (f"judged@{k}",)}
            macro[key]["n"] = len(rows)
        stats = {}
        for label in models:
            sub = {m.split("|", 1)[1]: rows for m, rows in per_query.items() if m.startswith(label + "|")}
            sub["bm25"] = bm25_rows
            stats[label] = A.journal_complete_paired_stats(sub, reference="hybrid", metrics=metrics)
        cross_models = {label: per_query.get(f"{label}|hybrid", {}) for label in models}
        best = max(models, key=lambda l: (macro.get(f"{l}|hybrid", {}).get(f"ndcg@{k}") or 0))
        stats["_entre_modeles_hybrid"] = A.journal_complete_paired_stats(cross_models, reference=best, metrics=metrics)
        report = {
            "corpus": corpus, "k": k, "depth": depth, "rrf_k0": A.RRF_K,
            "hybrid_weights": weights, "relevance_scale": "0-2 (seuil pertinent >= 1 ; nDCG gradué)",
            "unjudged_policy": "passage non jugé = non pertinent (pooling)",
            "rrf_fusion_key": "_pooled_content_key (identité du passage)",
            "n_queries_with_qrels": len(qrels),
            "macro": macro, "statistics": stats,
            "per_query": per_query,
            "cross_encoder_diagnostic": {l: A._cross_encoder_diagnostic(v) for l, v in logits_all.items()},
            "degraded_scores": A.get_degraded_summary(),
        }
        os.makedirs(out_tmp, exist_ok=True)
        A._pooled_write_tables(report, out_tmp, models, k)
        return report, ranked_keys

    # ── CHIFAA : exclusion + qrels nettoyés ──
    t0 = time.time()
    out = os.path.join(PR, "chifaa")
    qrels = json.load(open(os.path.join(out, "qrels.json"), encoding="utf-8"))
    pool = json.load(open(os.path.join(out, "pool.json"), encoding="utf-8"))["pool"]
    questions = {qid: pool[qid]["question"] for qid in pool if qrels.get(qid)}
    print(f"CHIFAA : construction des exclusions ({len(questions)} questions)…", flush=True)
    excl, xstats = X.build_exclusions(questions)
    state["excl"] = excl
    texts = {qid: {c["chunk_id"]: c["text"] for c in pool[qid]["candidates"]} for qid in questions}
    qrels_clean, removed_q = {}, {}
    for qid, qrel in qrels.items():
        ex = excl.get(X.norm(pool[qid]["question"])) if qid in pool else None
        drop = {c for c in qrel if ex is not None and c in texts.get(qid, {}) and X.is_excluded(ex, texts[qid][c])}
        qrels_clean[qid] = {c: v for c, v in qrel.items() if c not in drop}
        removed_q[qid] = {c: qrel[c] for c in drop}
    n_rm = sum(len(v) for v in removed_q.values())
    grades = {}
    for v in removed_q.values():
        for g in v.values():
            grades[str(g)] = grades.get(str(g), 0) + 1
    print(f"CHIFAA : {n_rm} jugements retirés des qrels (notes {grades}) ; "
          f"questions sans aucun passage pertinent après retrait : {sum(1 for q in qrels_clean.values() if not any(v >= 1 for v in q.values()))}", flush=True)
    with open(os.path.join(out, "qrels_exclusion_v2.json"), "w", encoding="utf-8") as f:
        json.dump({"qrels": qrels_clean, "removed": removed_q}, f, ensure_ascii=False, indent=1)
    report, ranked = evaluate("chifaa", qrels_clean, pool, os.path.join(PR, "chifaa_exclusion_v2_tmp"))
    report["exclusion"] = {k: v for k, v in xstats.items() if k != "par_question"}
    report["exclusion"]["retraits_listes"] = dict(state["removed"])
    report["exclusion"]["qrels_retires"] = {"n": n_rm, "notes": grades}
    report["exclusion"]["quasi_doublons"] = "non exclus (pas de règle simple, voir analyse B)"
    with open(os.path.join(out, "evaluation_humaine_poolee_exclusion_v2.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "ranked_lists_exclusion_v2.json"), "w", encoding="utf-8") as f:
        json.dump(ranked, f, ensure_ascii=False)
    shutil.copy2(os.path.join(PR, "chifaa_exclusion_v2_tmp", "tableaux_evaluation_humaine_chifaa.xlsx"),
                 os.path.join(out, "tableaux_evaluation_humaine_chifaa_exclusion_v2.xlsx"))
    print(f"CHIFAA terminé en {time.time() - t0:.0f} s ; retraits {state['removed']}", flush=True)

    # ── PDF : RRF par contenu + listes, sans exclusion ──
    t0 = time.time()
    state["excl"] = {}
    out = os.path.join(PR, "pdf")
    qrels = json.load(open(os.path.join(out, "qrels.json"), encoding="utf-8"))
    pool = json.load(open(os.path.join(out, "pool.json"), encoding="utf-8"))["pool"]
    print("PDF : index", A._pooled_corpus_models("pdf")["MiniLM-L12-v2"]["chroma_path"], flush=True)
    report, ranked = evaluate("pdf", qrels, pool, os.path.join(PR, "pdf_v2_tmp"))
    with open(os.path.join(out, "evaluation_humaine_poolee_pdf_v2.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "ranked_lists_pdf_v2.json"), "w", encoding="utf-8") as f:
        json.dump(ranked, f, ensure_ascii=False)
    shutil.copy2(os.path.join(PR, "pdf_v2_tmp", "tableaux_evaluation_humaine_pdf.xlsx"),
                 os.path.join(out, "tableaux_evaluation_humaine_pdf_v2.xlsx"))
    print(f"PDF terminé en {time.time() - t0:.0f} s", flush=True)

    bad = [p for p, h in before.items() if sha256(p) != h]
    print(f"SHA-256 des {len(before)} fichiers existants : {'tous identiques' if not bad else 'MODIFIÉS : ' + ', '.join(bad)}", flush=True)
    print("✅ terminé", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)   # évite le blocage à la sortie observé le 29/11 et le 30/11


if __name__ == "__main__":
    main()
