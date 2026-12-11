"""Analyses ajoutées dans la v11 (10 décembre 2026), à lancer depuis C:\\projetbasepdf\\prog_rag :
    python revision_v11\\analyses_v11.py
1. Statistiques d'annotation (pool humain) : distributions des notes, désaccords, Fleiss κ, Cohen κ pondéré,
   accord exact, avec IC bootstrap par question (2 000 tirages, graine 42).
2. Filtre anti-fuite strict sur Shifaa : retire aussi les passages dont >= 50 % des suites de 8 mots
   apparaissent dans la consultation de test (question + réponse), puis recalcule nDCG@5 pour dense, BM25 et RRF
   avec les fonctions du script Colab (colab2_eval_humaine.py), et les comparaisons appariées (Holm).
Entrées : colab2/export_eval_humaine.json, colab2/colab2_eval_humaine.py,
          ..\\BASECHIFAA_v2\\chifaa_v2_consultations.jsonl
Sortie  : revision_v11/resultats_analyses_v11.json
"""
import json, re, math, random, collections, os, sys
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import cohen_kappa_score
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "colab2", "colab2_eval_humaine.py"), encoding="utf-8").read()
ns = {"re": re, "math": math, "np": np, "wilcoxon": wilcoxon, "K": 5}
for a, b in [("def norm_ar", "def minmax"), ("def rrf", "RES = {}")]:
    exec(src[src.index(a):src.index(b)], ns)
norm, ir, rrf, paired, holm = ns["norm_ar"], ns["ir"], ns["rrf"], ns["paired"], ns["holm"]
EX = json.load(open(os.path.join(ROOT, "colab2", "export_eval_humaine.json"), encoding="utf-8"))["corpora"]
OUT = {"annotation": {}, "strict_leak": {}}


def fleiss(pairs):
    N, n = len(pairs), 2
    P = [sum(c * (c - 1) for c in collections.Counter(p).values()) / (n * (n - 1)) for p in pairs]
    pj = [sum(p.count(j) for p in pairs) / (N * n) for j in (0, 1, 2)]
    pe = sum(x * x for x in pj)
    return (np.mean(P) - pe) / (1 - pe)


for c, X in EX.items():
    a1, a2 = list(X["annotators"].values())
    keys = sorted(set(a1) & set(a2))
    byq = collections.defaultdict(list)
    for k in keys:
        byq[k.split("|")[0]].append((a1[k], a2[k]))
    qs = sorted(byq)

    def st(idx):
        pr = [p for q in idx for p in byq[q]]
        return (fleiss(pr), cohen_kappa_score([p[0] for p in pr], [p[1] for p in pr], weights="quadratic"),
                np.mean([p[0] == p[1] for p in pr]))
    rng = random.Random(42)
    B = np.array([st([rng.choice(qs) for _ in qs]) for _ in range(2000)])
    f, w, e = st(qs)
    ci = lambda i: [round(float(np.percentile(B[:, i], 2.5)), 3), round(float(np.percentile(B[:, i], 97.5)), 3)]
    OUT["annotation"][c] = {"fleiss": round(f, 3), "fleiss_ci95": ci(0), "weighted_kappa": round(w, 3), "weighted_kappa_ci95": ci(1),
                            "exact": round(e, 3), "exact_ci95": ci(2),
                            "disagreement": dict(collections.Counter(abs(a1[k] - a2[k]) for k in keys)),
                            "annotator1": dict(collections.Counter(a1[k] for k in keys)),
                            "annotator2": dict(collections.Counter(a2[k] for k in keys)),
                            "lower_grade": dict(collections.Counter(min(a1[k], a2[k]) for k in keys))}

E = EX["chifaa"]; qs = list(E["questions"]); qmax = E["qrels_median_up"]
tn = {norm(v): q for q, v in E["questions"].items()}
cons = collections.defaultdict(list)
with open(os.path.join(os.path.dirname(ROOT), "BASECHIFAA_v2", "chifaa_v2_consultations.jsonl"), encoding="utf-8") as fh:
    for line in fh:
        d = json.loads(line)
        if norm(d.get("title", "")) in tn:
            cons[tn[norm(d["title"])]].append(d)


def sh(t, n=8):
    w = norm(t).split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


title, strict = {q: set() for q in qs}, {q: set() for q in qs}
for q in qs:
    T = set().union(*[sh(d.get("question", "") + " " + d.get("answer", "")) for d in cons[q]])
    qn = norm(E["questions"][q])
    for lst in [E["bm25"][q]] + [E["dense"][m][q] for m in E["dense"]]:
        for cnd in lst:
            S = sh(cnd["text"])
            if qn in norm(cnd["text"]):
                title[q].add(cnd["key"]); strict[q].add(cnd["key"])
            if len(S & T) / max(1, len(S)) >= 0.5:
                strict[q].add(cnd["key"])
res = {}
for name, leak in [("reference", {q: set() for q in qs}), ("title", title), ("strict", strict)]:
    per = collections.defaultdict(dict)
    for q in qs:
        qrel = {k: g for k, g in qmax[q].items() if k not in leak[q]}
        bm = [x["key"] for x in E["bm25"][q] if x["key"] not in leak[q]]
        per["BM25"][q] = ir(bm, qrel)["ndcg@5"]
        for m in E["dense"]:
            d = [x["key"] for x in E["dense"][m][q] if x["key"] not in leak[q]]
            per[m + " dense"][q] = ir(d, qrel)["ndcg@5"]; per[m + " RRF"][q] = ir(rrf(bm, d), qrel)["ndcg@5"]
    res[name] = per
    OUT["strict_leak"][name] = {s: round(float(np.mean(list(v.values()))), 3) for s, v in per.items()}
OUT["strict_leak"]["n_removed"] = {"title": sum(map(len, title.values())), "strict": sum(map(len, strict.values()))}
P = res["strict"]
comps = [("e5-large dense", "MiniLM-L12-v2 dense"), ("e5-large dense", "mpnet-base-v2 dense"), ("e5-large dense", "AraBERT dense"),
         ("BM25", "e5-large RRF"), ("BM25", "e5-large dense")]
stt = {f"{a} vs {b}": paired([P[a][q] for q in qs], [P[b][q] for q in qs]) for a, b in comps}
for s, h in zip(stt.values(), holm([s["wilcoxon_p"] for s in stt.values()])):
    s["wilcoxon_p_holm"] = h
OUT["strict_leak"]["stats"] = stt
os.makedirs(os.path.join(ROOT, "revision_v11"), exist_ok=True)
json.dump(OUT, open(os.path.join(ROOT, "revision_v11", "resultats_analyses_v11.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(OUT["strict_leak"], indent=1)[:1500])
