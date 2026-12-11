"""Révision v10 - étape 1 (sur le PC, sans GPU) : préparer la validation humaine du juge LLM.

Tire un échantillon de réponses déjà jugées par le juge indépendant
(qwen/qwen3.8-27b), recalcule le contexte exactement comme le juge l'a reçu
(dense top-3, comme rejuger_juge_independant.py), et crée deux fichiers Excel
à l'aveugle, un par annotateur, sans le nom du modèle ni les notes du juge.

Usage (depuis C:\\projetbasepdf\\prog_rag) :
  ..\\venv\\Scripts\\python.exe revision_v10_colab\\rev1_preparer_validation_juge.py chifaa 60
Sorties (dans revision_v10_colab\\juge_<corpus>\\) :
  annotation_juge_A.xlsx, annotation_juge_B.xlsx  -> à remplir
  cle_echantillon.json                             -> ne pas montrer aux annotateurs
"""
import json, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # prog_rag
sys.path.insert(0, ROOT)
corpus = sys.argv[1] if len(sys.argv) > 1 else "chifaa"
n_total = int(sys.argv[2]) if len(sys.argv) > 2 else 60
SRC = os.path.join(ROOT, f"embedding_model_comparison_{corpus}.json")
JUDGE = os.path.join(ROOT, f"e2e_juge_independant_{corpus}.json")
for p in (SRC, JUDGE):
    if not os.path.exists(p):
        sys.exit(f"Fichier introuvable : {p}")

sys.argv = [sys.argv[0], "--corpus", corpus]
import appllm_directml as A  # noqa: E402
from openpyxl import Workbook  # noqa: E402
from openpyxl.styles import Alignment, Font  # noqa: E402

src = json.load(open(SRC, encoding="utf-8"))
judge = json.load(open(JUDGE, encoding="utf-8"))
questions = {str(q["index"]): q["question"] for q in src["question_details"]}
answers = {lab: {str(r["index"]): r.get("generated_answer") for r in rows}
           for lab, rows in src["per_model_details"].items()}
models = list(judge["per_model"].keys())
per_model = n_total // len(models)

rng = random.Random(42)
sample = []
for lab in models:
    det = judge["per_model"][lab]["details"]
    ok = sorted((qi for qi, j in det.items() if j and answers.get(lab, {}).get(qi)), key=int)
    for qi in rng.sample(ok, per_model):
        sample.append({"model": lab, "q": qi, "judge": {k: det[qi][k] for k in
                       ("groundedness", "faithfulness", "answer_relevance", "hallucination_rate")}})
rng.shuffle(sample)

K_RETRIEVAL = getattr(A, "TOP_K_RETRIEVAL", 10)
K_FINAL = getattr(A, "TOP_K_FINAL", 3)
dbs = {}
for i, s in enumerate(sample, 1):
    lab = s["model"]
    if lab not in dbs:
        dbs[lab], _ = A._load_chroma_for_model(lab, A.EMBEDDING_CORPORA[corpus][lab])
    res = A.similarity_search_with_bounded_relevance(dbs[lab], questions[s["q"]], k=K_RETRIEVAL)
    s["context"] = "\n\n".join(d.page_content for d, _ in res[:K_FINAL])
    s["id"] = f"J{i:03d}"
    print(f"{s['id']} contexte recalculé", flush=True)

out = os.path.join(HERE, f"juge_{corpus}")
os.makedirs(out, exist_ok=True)
json.dump({"corpus": corpus, "seed": 42, "items": [{k: s[k] for k in ("id", "model", "q", "judge")} for s in sample]},
          open(os.path.join(out, "cle_echantillon.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

CRIT = ["groundedness", "faithfulness", "answer_relevance", "hallucination"]
GUIDE = [
    ("Échelle", "Pour chaque critère : 0, 0.5 ou 1. Ne regardez que la question, le contexte et la réponse."),
    ("groundedness", "La réponse est-elle appuyée par le contexte ? 1 = tout est appuyé ; 0.5 = en partie ; 0 = presque rien."),
    ("faithfulness", "La réponse déforme-t-elle ou contredit-elle le contexte ? 1 = aucune déformation ; 0.5 = une déformation mineure ; 0 = contradiction nette."),
    ("answer_relevance", "La réponse traite-t-elle la question posée ? 1 = oui, directement ; 0.5 = en partie ; 0 = non."),
    ("hallucination", "Part des affirmations NON appuyées par le contexte. 0 = aucune ; 0.5 = une partie ; 1 = la plupart. (Plus bas = mieux.)"),
    ("Règle", "Travaillez seul, sans discuter avec l'autre annotateur. Ne modifiez pas les colonnes A à D."),
]
for who in ("A", "B"):
    wb = Workbook(); ws = wb.active; ws.title = "annotation"
    ws.append(["id", "question", "contexte", "reponse"] + CRIT + ["commentaire"])
    for s in sample:
        ws.append([s["id"], questions[s["q"]], s["context"], answers[s["model"]][s["q"]]] + [None] * 5)
    for col, w in zip("ABCDEFGHI", (7, 40, 90, 70, 14, 14, 16, 14, 30)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row[1:4]:
            c.alignment = Alignment(wrap_text=True, vertical="top", readingOrder=2)
    for c in ws[1]:
        c.font = Font(bold=True)
    g = wb.create_sheet("consignes")
    for r in GUIDE:
        g.append(list(r))
    g.column_dimensions["A"].width = 18; g.column_dimensions["B"].width = 120
    wb.save(os.path.join(out, f"annotation_juge_{who}.xlsx"))
print(f"OK : {len(sample)} réponses -> {out}")
