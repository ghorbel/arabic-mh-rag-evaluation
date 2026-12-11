"""Prépare les fichiers prêts à remplir pour les étapes restantes de l'article.

1) Annotation du pool (à l'aveugle) : découpe annotation_<corpus>_A_REMPLIR.xlsx
   en lots de 50 questions, une copie par annotateur.
   -> pooled_results/<corpus>/annotateurs/annotation_<corpus>_lotN_annotateurA.xlsx
2) Vérification manuelle de l'ablation (avec / sans RAG) : échantillon de
   50 questions par corpus, les 2 réponses (avec et sans RAG) mélangées et
   SANS indication de la condition (à l'aveugle).
   -> verification_ablation/verification_ablation_<corpus>_annotateurA.xlsx
   -> verification_ablation/CLE_NE_PAS_OUVRIR_<corpus>.json (pour l'analyse)

Les fichiers d'origine ne sont jamais modifiés. Un fichier déjà présent n'est
pas écrasé.
Usage : ..\\venv\\Scripts\\python.exe preparer_fichiers_annotation.py
"""
import json
import os
import random

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.dirname(os.path.abspath(__file__))
ANNOTATEURS = ["annotateur1", "annotateur2"]
TAILLE_LOT = 50
N_ECHANTILLON = 50
SEED_ECHANTILLON = 2611


def _save_new(wb, path):
    if os.path.exists(path):
        print(f"  déjà présent, non écrasé : {path}")
        return
    wb.save(path)
    print(f"  écrit : {path}")


def lots_pool(corpus):
    src = os.path.join(ROOT, "pooled_results", corpus, f"annotation_{corpus}_A_REMPLIR.xlsx")
    out = os.path.join(ROOT, "pooled_results", corpus, "annotateurs")
    os.makedirs(out, exist_ok=True)
    rows = [r for r in load_workbook(src, read_only=True).worksheets[0].iter_rows(min_row=2, values_only=True)
            if r and r[0] is not None]
    qids = sorted({r[0] for r in rows})
    for li in range(0, len(qids), TAILLE_LOT):
        lot_q = set(qids[li:li + TAILLE_LOT])
        lot_rows = [r for r in rows if r[0] in lot_q]
        n_lot = li // TAILLE_LOT + 1
        for a in ANNOTATEURS:
            wb = Workbook()
            ws = wb.active
            ws.title = "annotation"
            ws.append(["Query_ID", "Question", "Chunk_ID", "Passage", "Pertinence (0/1/2)", "Commentaire"])
            for c in ws[1]:
                c.font = Font(bold=True)
            for r in lot_rows:
                ws.append([r[0], r[1], r[2], r[3], None, None])
            dv = DataValidation(type="whole", operator="between", formula1="0", formula2="2", allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"E2:E{ws.max_row}")
            for col, w in zip("ABCDEF", (9, 40, 16, 100, 14, 25)):
                ws.column_dimensions[col].width = w
            for row in ws.iter_rows(min_row=2):
                for c in row:
                    c.alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"
            g = wb.create_sheet("guide")
            for line in (f"Lot {n_lot} ({len(lot_q)} questions, {len(lot_rows)} passages) - {a}",
                         "Pour chaque passage, juger s'il aide à répondre à la question :",
                         "0 = non pertinent ; 1 = partiellement pertinent ; 2 = très pertinent.",
                         "Noter TOUS les passages d'une question (un passage non noté compte comme 0).",
                         "Travailler seul, sans regarder les notes de l'autre annotateur.",
                         "Le modèle qui a récupéré le passage n'est pas indiqué (annotation à l'aveugle).",
                         "Ne pas modifier les colonnes Query_ID et Chunk_ID."):
                g.append([line])
            _save_new(wb, os.path.join(out, f"annotation_{corpus}_lot{n_lot}_{a}.xlsx"))


def echantillon_ablation(corpus):
    src = os.path.join(ROOT, f"scenario_comparison_table_{corpus}.json")
    out = os.path.join(ROOT, "verification_ablation")
    os.makedirs(out, exist_ok=True)
    rows = json.load(open(src, encoding="utf-8"))
    by_q = {}
    for r in rows:
        by_q.setdefault(str(r["question_id"]), {})[r["scenario_type"]] = r
    qids = sorted(q for q, d in by_q.items() if "S1" in d and "S2" in d)
    rng = random.Random(f"{SEED_ECHANTILLON}-{corpus}")
    sample = sorted(rng.sample(qids, N_ECHANTILLON), key=int)
    items = []
    for q in sample:
        for sc in ("S1", "S2"):
            items.append((q, sc, by_q[q][sc]))
    rng.shuffle(items)
    key = {}
    for i, (q, sc, r) in enumerate(items, 1):
        key[f"V{i:03d}"] = {"question_id": q, "scenario": sc, "scenario_label": r["scenario_label"],
                            "answer_similarity_auto": r["answer_similarity_auto"],
                            "is_correct_auto": r["is_correct_auto"]}
    key_path = os.path.join(out, f"CLE_NE_PAS_OUVRIR_{corpus}.json")
    if not os.path.exists(key_path):
        json.dump({"corpus": corpus, "seed": SEED_ECHANTILLON, "n_questions": N_ECHANTILLON, "items": key},
                  open(key_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  écrit : {key_path}")
    for a in ANNOTATEURS:
        wb = Workbook()
        ws = wb.active
        ws.title = "verification"
        ws.append(["Item_ID", "Question", "Réponse de référence (spécialiste)", "Réponse à juger",
                   "Jugement (Correct / Partiel / Incorrect)", "Commentaire"])
        for c in ws[1]:
            c.font = Font(bold=True)
        for i, (q, sc, r) in enumerate(items, 1):
            ws.append([f"V{i:03d}", r["question"], r["reference_answer"], r["generated_answer"], None, None])
        dv = DataValidation(type="list", formula1='"Correct,Partiel,Incorrect"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"E2:E{ws.max_row}")
        for col, w in zip("ABCDEF", (8, 30, 70, 70, 16, 25)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        g = wb.create_sheet("guide")
        for line in (f"Vérification manuelle - corpus {corpus} - {a} - {len(items)} réponses",
                     "Chaque question apparaît deux fois, avec deux réponses différentes, dans le désordre.",
                     "On ne sait pas quelle réponse a été produite avec ou sans recherche documentaire : c'est voulu.",
                     "Correct : la réponse traite la question, ne contient pas d'erreur, et va dans le sens de la référence.",
                     "Partiel : utile mais incomplète, trop vague, ou avec une imprécision mineure.",
                     "Incorrect : hors sujet, fausse, ou contredit la référence.",
                     "La longueur et le style ne comptent pas (la référence est beaucoup plus longue).",
                     "Travailler seul, sans regarder le jugement de l'autre annotateur."):
            g.append([line])
        _save_new(wb, os.path.join(out, f"verification_ablation_{corpus}_{a}.xlsx"))


if __name__ == "__main__":
    for corpus in ("chifaa", "pdf"):
        print(f"== {corpus} : lots du pool")
        lots_pool(corpus)
        print(f"== {corpus} : échantillon de l'ablation")
        echantillon_ablation(corpus)
