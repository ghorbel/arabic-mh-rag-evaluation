"""Expérience 2 (v11) : validation du juge avec un deuxième annotateur (réponse au reviewer 2).

Annotateur 1 = l'auteur (moyenne de ses deux passes A et B, déjà faites).
Annotateur 2 = une autre personne, qui remplit annotation_juge_C.xlsx (copie de annotation_juge_C_vierge.xlsx),
sans voir les notes de l'auteur ni celles du juge.
Calcule, pour groundedness, faithfulness et answer_relevance :
  - l'accord entre les deux annotateurs (κ de Cohen à pondération quadratique, accord exact), avec IC bootstrap ;
  - l'accord entre le juge et la moyenne des deux annotateurs (ρ de Spearman, κ pondéré, écart absolu moyen).
Usage, depuis C:\\projetbasepdf\\prog_rag :
  python revision_v11\\exp2_analyser_deux_annotateurs.py
Entrées : revision_v10_colab\\juge_chifaa\\annotation_juge_A.xlsx, _B.xlsx, cle_echantillon.json
          revision_v11\\annotation_juge_C.xlsx (rempli)
Sortie  : revision_v11\\exp2_deux_annotateurs.json
"""
import json, os, random, sys
from openpyxl import load_workbook
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
J = os.path.join(ROOT, "revision_v10_colab", "juge_chifaa")
C = ["groundedness", "faithfulness", "answer_relevance"]


def read(path, who):
    ws = load_workbook(path, data_only=True)["annotation"]; h = [c.value for c in ws[1]]; out = {}
    for r in ws.iter_rows(min_row=2, values_only=True):
        r = dict(zip(h, r))
        if not r["id"]:
            continue
        bad = [c for c in C if str(r[c]).replace(",", ".") not in ("0", "0.5", "1", "0.0", "1.0")]
        if bad:
            sys.exit(f"{who}, {r['id']} : note manquante ou invalide pour {bad}")
        out[r["id"]] = {c: float(str(r[c]).replace(",", ".")) for c in C}
    return out


A = read(os.path.join(J, "annotation_juge_A.xlsx"), "A"); B = read(os.path.join(J, "annotation_juge_B.xlsx"), "B")
Cn = read(os.path.join(HERE, "annotation_juge_C.xlsx"), "C")
key = json.load(open(os.path.join(J, "cle_echantillon.json"), encoding="utf-8"))["items"]
ids = [it["id"] for it in key]
lv = lambda x: min((0.0, 0.5, 1.0), key=lambda l: abs(l - x))
lab = lambda v: [int(round(lv(x) * 2)) for x in v]
wk = lambda a, b: cohen_kappa_score(lab(a), lab(b), weights="quadratic", labels=[0, 1, 2])


def boot(f, *cols):
    rng = random.Random(42); m = len(cols[0]); v = []
    for _ in range(2000):
        idx = [rng.randrange(m) for _ in range(m)]
        try:
            x = float(f(*[[c[i] for i in idx] for c in cols]))
            if x == x:
                v.append(x)
        except Exception:
            pass
    v.sort(); return [round(v[int(.025 * len(v))], 3), round(v[int(.975 * len(v)) - 1], 3)]


res = {"n": len(ids), "criteres": {}}
for c in C:
    a = [(A[i][c] + B[i][c]) / 2 for i in ids]; b = [Cn[i][c] for i in ids]
    h = [(x + y) / 2 for x, y in zip(a, b)]; j = [it["judge"][c] for it in key]
    res["criteres"][c] = {
        "kappa_annotateurs": round(wk(a, b), 3), "kappa_annotateurs_IC95": boot(wk, a, b),
        "accord_exact": round(sum(lv(x) == y for x, y in zip(a, b)) / len(a), 3),
        "spearman_juge_humains": round(float(spearmanr(j, h).correlation), 3),
        "spearman_IC95": boot(lambda x, y: spearmanr(x, y).correlation, j, h),
        "kappa_juge_humains": round(wk([lv(x) for x in j], [lv(x) for x in h]), 3),
        "ecart_absolu_moyen": round(sum(abs(x - y) for x, y in zip(j, h)) / len(h), 3),
        "moyenne_auteur": round(sum(a) / len(a), 3), "moyenne_annotateur2": round(sum(b) / len(b), 3),
        "moyenne_juge": round(sum(j) / len(j), 3)}
json.dump(res, open(os.path.join(HERE, "exp2_deux_annotateurs.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))
