"""Fusionne les lots déjà remplis d'un même annotateur en un seul fichier,
pour que --pooled-import compte bien UN fichier par annotateur.

Usage (depuis C:\\projetbasepdf\\prog_rag) :
  ..\\venv\\Scripts\\python.exe fusionner_lots_annotation.py chifaa
  ..\\venv\\Scripts\\python.exe fusionner_lots_annotation.py pdf
Résultat : pooled_results/<corpus>/annotateurs/FUSION_<corpus>_<annotateur>.xlsx
(réécrit à chaque lancement : il ne contient que des copies des notes).
Seules les questions dont TOUS les passages sont notés sont gardées
(un passage non noté compterait comme 0 dans l'évaluation).
"""
import glob
import os
import re
import sys

from openpyxl import Workbook, load_workbook

ROOT = os.path.dirname(os.path.abspath(__file__))
corpus = sys.argv[1] if len(sys.argv) > 1 else "chifaa"
d = os.path.join(ROOT, "pooled_results", corpus, "annotateurs")
par_annot = {}
for path in sorted(glob.glob(os.path.join(d, f"annotation_{corpus}_lot*_*.xlsx"))):
    m = re.search(r"_lot\d+_(.+)\.xlsx$", os.path.basename(path))
    par_annot.setdefault(m.group(1), []).append(path)

for annot, paths in par_annot.items():
    par_q = {}
    for p in paths:
        for r in load_workbook(p, read_only=True).worksheets[0].iter_rows(min_row=2, values_only=True):
            if r and r[0] is not None:
                par_q.setdefault(r[0], []).append(r)
    complets = {q: rs for q, rs in par_q.items() if all(r[4] not in (None, "") for r in rs)}
    partiels = [q for q, rs in par_q.items() if q not in complets and any(r[4] not in (None, "") for r in rs)]
    wb = Workbook()
    ws = wb.active
    ws.append(["Query_ID", "Question", "Chunk_ID", "Passage", "Pertinence (0/1/2)", "Commentaire"])
    for q in sorted(complets):
        for r in complets[q]:
            ws.append(list(r[:6]))
    out = os.path.join(d, f"FUSION_{corpus}_{annot}.xlsx")
    wb.save(out)
    print(f"{annot} : {len(complets)} questions complètes"
          + (f", {len(partiels)} commencées mais incomplètes (ignorées) : {', '.join(sorted(partiels)[:10])}" if partiels else "")
          + f" -> {out}")
