"""Révision v10 - taux d'erreur OCR (CER et WER) du corpus de livres.

Pour chaque page tirée (une par fichier PDF, graine 42) :
  pXX_texte_indexe.txt : le texte de la page tel qu'il est dans l'index ChromaDB
                         (sortie Tesseract du pipeline, reconstruite depuis BASEPDF\\dbpsye5large)
  pXX_reference.txt    : le même texte, corrigé à la main d'après pXX_image.png
  CER = (substitutions + suppressions + insertions de caractères) / caractères de la référence
  WER = même calcul sur les mots
Normalisation identique des deux textes : NFKC, tatweel retiré, espaces réduits.
Taux global = somme des erreurs / somme des longueurs ; IC bootstrap 95 % sur les pages
(2 000 tirages, graine 42).
"""
import json, os, random, re, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "ocr")


def norm(t):
    t = unicodedata.normalize("NFKC", t).replace("ـ", "").replace("﻿", "")
    return re.sub(r"\s+", " ", t).strip()


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


meta = json.load(open(os.path.join(D, "pages.json"), encoding="utf-8"))
rows, non_corrigees = [], []
for m in meta:
    o = norm(open(os.path.join(D, f"{m['id']}_texte_indexe.txt"), encoding="utf-8").read())
    r = norm(open(os.path.join(D, f"{m['id']}_reference.txt"), encoding="utf-8").read())
    if o == r:
        non_corrigees.append(m["id"])
    x = {**m, "err_c": lev(o, r), "n_c": len(r), "err_w": lev(o.split(), r.split()), "n_w": len(r.split())}
    rows.append(x)
    print(f"{m['id']} CER {x['err_c'] / x['n_c']:.2%}  WER {x['err_w'] / x['n_w']:.2%}  ({m['fichier']}, p. {m['page']})")
if non_corrigees:
    print("\nATTENTION : référence identique au texte indexé (pas encore corrigée ?) :", ", ".join(non_corrigees))


def rate(rs, e, n):
    return sum(x[e] for x in rs) / sum(x[n] for x in rs)


def ci(e, n):
    rng = random.Random(42)
    v = sorted(rate([rng.choice(rows) for _ in rows], e, n) for _ in range(2000))
    return [round(v[50], 4), round(v[1949], 4)]


res = {"n_pages": len(rows), "CER": round(rate(rows, "err_c", "n_c"), 4), "CER_IC95": ci("err_c", "n_c"),
       "WER": round(rate(rows, "err_w", "n_w"), 4), "WER_IC95": ci("err_w", "n_w"),
       "caracteres_reference": sum(x["n_c"] for x in rows), "mots_reference": sum(x["n_w"] for x in rows),
       "pages_non_corrigees": non_corrigees, "pages": rows}
json.dump(res, open(os.path.join(D, "resultats_ocr.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"\nGLOBAL : CER {res['CER']:.2%} {res['CER_IC95']}  WER {res['WER']:.2%} {res['WER_IC95']}  "
      f"({res['caracteres_reference']} caractères, {res['mots_reference']} mots, {len(rows)} pages)")
