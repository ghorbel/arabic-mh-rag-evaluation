"""Fusionne les lots annotés (dossier pooled_results/chifaa/annotateur_final/<corpus>/)
en un fichier par annotateur et par corpus, pour --pooled-import.
Sortie : pooled_results/<corpus>/import_final/annotateur1.xlsx et annotateur2.xlsx
(fichiers nouveaux ; les fichiers annotés ne sont pas modifiés)."""
import glob
import os
import re

from openpyxl import Workbook, load_workbook

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pooled_results")
SRC = os.path.join(ROOT, "chifaa", "annotateur_final")
for corpus in ("chifaa", "pdf"):
    out = os.path.join(ROOT, corpus, "import_final")
    os.makedirs(out, exist_ok=True)
    groups = {}
    for p in sorted(glob.glob(os.path.join(SRC, corpus, f"annotation_{corpus}_lot*_annotateur*_annote.xlsx"))):
        a = re.search(r"_(annotateur\d)_annote", p).group(1)
        groups.setdefault(a, []).append(p)
    for a, files in groups.items():
        wb = Workbook(); ws = wb.active
        ws.append(["Query_ID", "Question", "Chunk_ID", "Passage", "Pertinence (0/1/2)", "Commentaire"])
        n = 0
        for p in files:
            src = load_workbook(p, read_only=True)
            for r in src.worksheets[0].iter_rows(min_row=2, values_only=True):
                if r and r[0] is not None:
                    ws.append(list(r[:6])); n += 1
            src.close()
        dst = os.path.join(out, f"{a}.xlsx")
        wb.save(dst)
        print(corpus, a, len(files), "lots,", n, "lignes ->", dst)
