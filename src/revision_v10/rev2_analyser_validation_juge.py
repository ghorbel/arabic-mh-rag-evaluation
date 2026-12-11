"""Révision v10 - étape 2 : comparer le juge LLM aux deux annotateurs.

Usage (depuis C:\\projetbasepdf\\prog_rag) :
  (Colab : cellule 2 du notebook) python rev2_analyser_validation_juge.py chifaa
Lit juge_<corpus>\\annotation_juge_A.xlsx, annotation_juge_B.xlsx et cle_echantillon.json.
Écrit juge_<corpus>\\resultats_validation_juge.json et .md.

Calculs, par critère :
  - accord entre annotateurs : kappa de Cohen à pondération quadratique ;
  - note humaine = moyenne des deux annotateurs ;
  - accord juge-humains : corrélation de Spearman (rho), kappa pondéré
    (note du juge arrondie à 0 / 0.5 / 1) et écart absolu moyen, avec
    intervalles de confiance bootstrap à 95 % (2 000 tirages, graine 42) ;
  - moyennes par modèle : humains contre juge (le classement est-il le même ?).
"""
import json, os, random, sys
from openpyxl import load_workbook
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
corpus = sys.argv[1] if len(sys.argv) > 1 else "chifaa"
D = os.path.join(HERE, f"juge_{corpus}")
CRIT = ["groundedness", "faithfulness", "answer_relevance", "hallucination"]
JKEY = {"hallucination": "hallucination_rate"}
LEVELS = [0.0, 0.5, 1.0]


def read(who):
    ws = load_workbook(os.path.join(D, f"annotation_juge_{who}.xlsx"), data_only=True)["annotation"]
    head = [c.value for c in ws[1]]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        r = dict(zip(head, row))
        if r["id"]:
            vals = {c: r[c] for c in CRIT}
            bad = [c for c, v in vals.items() if v not in (0, 0.5, 1, "0", "0.5", "1", "0,5")]
            if bad:
                sys.exit(f"Annotateur {who}, {r['id']} : valeur manquante ou invalide pour {bad}")
            out[r["id"]] = {c: float(str(v).replace(",", ".")) for c, v in vals.items()}
    return out


def to_level(x):
    return min(LEVELS, key=lambda l: abs(l - x))


def lab(v):
    return [int(round(x * 2)) for x in v]          # 0, 0.5, 1 -> 0, 1, 2


def wkappa(a, b):
    return cohen_kappa_score(lab(a), lab(b), weights="quadratic", labels=[0, 1, 2])


def boot(f, *cols, n=2000):
    rng = random.Random(42); m = len(cols[0]); vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        try:
            v = f(*[[c[i] for i in idx] for c in cols])
            if v == v:
                vals.append(v)
        except Exception:
            pass
    vals.sort()
    return [round(float(vals[int(0.025 * len(vals))]), 3), round(float(vals[int(0.975 * len(vals)) - 1]), 3)] if vals else None


key = json.load(open(os.path.join(D, "cle_echantillon.json"), encoding="utf-8"))["items"]
A, B = read("A"), read("B")
ids = [it["id"] for it in key]
res = {"corpus": corpus, "n": len(ids), "criteres": {}, "par_modele": {}}
for c in CRIT:
    a = [A[i][c] for i in ids]; b = [B[i][c] for i in ids]
    h = [(x + y) / 2 for x, y in zip(a, b)]
    j = [it["judge"][JKEY.get(c, c)] for it in key]
    jl = [to_level(x) for x in j]
    hl = [to_level(x) for x in h]
    rho = spearmanr(j, h).correlation
    res["criteres"][c] = {
        "kappa_annotateurs": round(float(wkappa(a, b)), 3),
        "kappa_annotateurs_IC95": boot(wkappa, a, b),
        "spearman_juge_humains": round(float(rho), 3),
        "spearman_IC95": boot(lambda x, y: spearmanr(x, y).correlation, j, h),
        "kappa_juge_humains": round(float(wkappa(jl, hl)), 3),
        "kappa_juge_humains_IC95": boot(wkappa, jl, hl),
        "ecart_absolu_moyen": round(sum(abs(x - y) for x, y in zip(j, h)) / len(h), 3),
        "moyenne_humains": round(sum(h) / len(h), 3),
        "moyenne_juge": round(sum(j) / len(j), 3),
    }
for m in sorted({it["model"] for it in key}):
    sel = [k for k, it in enumerate(key) if it["model"] == m]
    res["par_modele"][m] = {c: {"humains": round(sum((A[ids[k]][c] + B[ids[k]][c]) / 2 for k in sel) / len(sel), 3),
                                "juge": round(sum(key[k]["judge"][JKEY.get(c, c)] for k in sel) / len(sel), 3)}
                            for c in CRIT} | {"n": len(sel)}
json.dump(res, open(os.path.join(D, "resultats_validation_juge.json"), "w", encoding="utf-8"), indent=1)

L = [f"# Validation du juge LLM ({corpus}, n = {len(ids)})", "",
     "| Critère | κ annotateurs | ρ juge–humains [IC95] | κ juge–humains | Écart moyen | Moy. humains | Moy. juge |",
     "|---|---|---|---|---|---|---|"]
for c, r in res["criteres"].items():
    L.append(f"| {c} | {r['kappa_annotateurs']} | {r['spearman_juge_humains']} {r['spearman_IC95']} | "
             f"{r['kappa_juge_humains']} | {r['ecart_absolu_moyen']} | {r['moyenne_humains']} | {r['moyenne_juge']} |")
L += ["", "## Moyennes par modèle (humains / juge)", "", "| Modèle | n | " + " | ".join(CRIT) + " |",
      "|---|---|" + "---|" * len(CRIT)]
for m, r in res["par_modele"].items():
    L.append(f"| {m} | {r['n']} | " + " | ".join(f"{r[c]['humains']} / {r[c]['juge']}" for c in CRIT) + " |")
open(os.path.join(D, "resultats_validation_juge.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
