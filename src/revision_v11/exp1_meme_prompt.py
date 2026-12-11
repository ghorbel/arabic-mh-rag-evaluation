"""Expérience 1 (v11) : même prompt avec et sans contexte (réponse aux reviewers 2 et 3).

Le tableau 10 compare deux prompts différents (sans retrieval : « réponds avec tes
connaissances générales » ; avec retrieval : prompt de l'application). Ici, on garde
le prompt de l'application (PROMPT_TEMPLATE) et on change SEULEMENT le contexte :
  S1b = prompt de l'application, bloc des passages vide (nouvelle génération)
  S2  = prompt de l'application avec les 3 passages (réponses déjà générées, run 3)
Mêmes 300 questions que le tableau 10, même générateur (openai/gpt-oss-120b sur Groq).

Usage, depuis C:\\projetbasepdf\\prog_rag (PowerShell, venv activé) :
  python revision_v11\\exp1_meme_prompt.py chifaa
  python revision_v11\\exp1_meme_prompt.py pdf
Le script reprend où il s'était arrêté s'il est relancé (sauvegarde toutes les 10 questions).
Sortie : revision_v11\\exp1_meme_prompt_<corpus>.json
"""
import json, os, random, sys
corpus = sys.argv[1] if len(sys.argv) > 1 else "chifaa"
assert corpus in ("chifaa", "pdf"), "corpus : chifaa ou pdf"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
SRC = {"chifaa": "scenario_comparison_table_chifaa_sans_fuite_k10.json",
       "pdf": "scenario_comparison_table_pdf_v2_k10.json"}[corpus]
OUT = os.path.join(HERE, f"exp1_meme_prompt_{corpus}.json")
sys.argv = [sys.argv[0], "--corpus", corpus]
import numpy as np                                         # noqa: E402
from scipy.stats import wilcoxon, binomtest                # noqa: E402
import appllm_directml as A                                # noqa: E402
from langchain_core.prompts import ChatPromptTemplate      # noqa: E402

rows = json.load(open(os.path.join(ROOT, SRC), encoding="utf-8"))
# Clé = texte de la question : le fichier PDF fusionne 4 lots de 75 questions dont les
# numéros (question_id) recommencent à 1 ; le texte, lui, est unique (300 questions).
qs = {}
for r in rows:
    qs.setdefault(r["question"], {})[r["scenario_type"]] = r
qids = list(qs)
out = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {"corpus": corpus, "source": SRC, "rows": {}}
out["rows"] = {v["question"]: v for v in out["rows"].values()}   # reprise d'un ancien fichier (clé = numéro)
out.pop("summary", None); out.pop("f1", None); out.pop("abstention_flag", None)
EMPTY = "(لا توجد نصوص مسترجعة)"   # « aucun texte récupéré »
for n, qi in enumerate(qids, 1):
    key = qi
    if key in out["rows"]:
        continue
    q = qi
    prompt = ChatPromptTemplate.from_template(A.PROMPT_TEMPLATE).format(context=EMPTY, question=q)
    try:
        ans, llm = A.ask_llm_with_provider(prompt)
    except Exception as e:
        print(f"[{n}/{len(qids)}] erreur : {e} (question sautée, relancer le script)")
        continue
    out["rows"][key] = {"question": q, "S1b_answer": ans, "llm": llm}
    print(f"[{n}/{len(qids)}] ok", flush=True)
    if n % 10 == 0:
        json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

done = [qi for qi in qids if qi in out["rows"]]
if len(done) < len(qids):
    sys.exit(f"{len(qids) - len(done)} questions sans réponse : relancer le script pour les compléter.")
ref = [qs[qi]["S2"]["reference_answer"] for qi in done]
f = {}
for cond, texts in [("S1_no_rag_prompt", [qs[qi]["S1"]["generated_answer"] for qi in done]),
                    ("S1b_app_prompt_empty", [out["rows"][qi]["S1b_answer"] for qi in done]),
                    ("S2_app_prompt_context", [qs[qi]["S2"]["generated_answer"] for qi in done])]:
    f[cond] = [float(min(1.0, max(0.0, x))) for x in A.compute_bertscore(texts, ref)]
    print(cond, "BERTScore calculé")
ABST = ["لا توجد", "لا تتضمن", "لم ترد", "لا تحتوي", "لا يمكنني", "لا تتوفر", "غير متوفرة", "النصوص المسترجعة"]
abst = [any(k in out["rows"][qi]["S1b_answer"] for k in ABST) for qi in done]


def compare(a, b):
    a, b = np.array(a), np.array(b); d = b - a
    rng = np.random.default_rng(42)
    boots = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    ya, yb = a >= 0.70, b >= 0.70
    n01, n10 = int((~ya & yb).sum()), int((ya & ~yb).sum())
    return {"mean_a": float(a.mean()), "mean_b": float(b.mean()), "mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p": float(wilcoxon(a, b).pvalue), "higher": int((d > 0).sum()), "lower": int((d < 0).sum()),
            "close_a": int(ya.sum()), "close_b": int(yb.sum()), "discordant_b_only": n01, "discordant_a_only": n10,
            "mcnemar_exact_p": float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0}


out["summary"] = {"n": len(done),
                  "same_prompt_S1b_vs_S2": compare(f["S1b_app_prompt_empty"], f["S2_app_prompt_context"]),
                  "table10_S1_vs_S2_recomputed": compare(f["S1_no_rag_prompt"], f["S2_app_prompt_context"]),
                  "S1b_abstention_heuristic": int(sum(abst))}
out["f1"] = {c: dict(zip(done, v)) for c, v in f.items()}
out["abstention_flag"] = dict(zip(done, abst))
json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out["summary"], indent=1))
