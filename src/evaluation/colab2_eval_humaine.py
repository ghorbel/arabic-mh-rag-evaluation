# COLAB2 : script autonome, tout tourne sur Google Colab, entrées et sorties dans Google Drive (MyDrive/colab2).
# Avant de lancer : copier dans MyDrive/colab2 les deux fichiers
#   - export_eval_humaine.json   (listes classées et jugements humains, déjà produit)
#   - colab2_eval_humaine.py     (ce script)
# Dans Colab : Exécution > Modifier le type d'exécution > GPU T4, puis dans une cellule :
#   from google.colab import drive; drive.mount('/content/drive')
#   !python /content/drive/MyDrive/colab2/colab2_eval_humaine.py
# Résultat : MyDrive/colab2/resultats_colab_eval_humaine.json (+ journal et points de reprise).
# Si Colab se déconnecte, relancer la même cellule : le calcul reprend là où il s'était arrêté.
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers", "bert-score", "scipy"], check=True)

import json, math, re, random, os, time
import numpy as np, torch
from scipy.stats import wilcoxon
from sentence_transformers import SentenceTransformer, CrossEncoder
from bert_score import BERTScorer

DIR = os.environ.get("COLAB2_DIR", "/content/drive/MyDrive/colab2")
assert os.path.isdir(DIR), "Google Drive n'est pas monté ou le dossier MyDrive/colab2 n'existe pas : exécuter d'abord  from google.colab import drive; drive.mount('/content/drive')"
assert os.path.isfile(DIR + "/export_eval_humaine.json"), "export_eval_humaine.json introuvable dans MyDrive/colab2"
CKPT = DIR + "/points_de_reprise"; os.makedirs(CKPT, exist_ok=True)
LOG = open(DIR + "/journal_colab2.txt", "a", encoding="utf-8")


def log(*a):
    m = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(m, flush=True); LOG.write(m + chr(10)); LOG.flush()


DEV = "cuda" if torch.cuda.is_available() else "cpu"
log("device:", DEV)
EXP = json.load(open(DIR + "/export_eval_humaine.json", encoding="utf-8"))
K = 5
MODELS = {"MiniLM-L12-v2": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
          "mpnet-base-v2": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
          "e5-large": "intfloat/multilingual-e5-large",
          "AraBERT": "aubmindlab/bert-base-arabertv2"}
CE = CrossEncoder("Omartificial-Intelligence-Space/ARA-Reranker-V1", device=DEV)
BS = BERTScorer(lang="ar", rescale_with_baseline=False, device=DEV)


def ce_logits(q, texts):
    pairs = [(q, t) for t in texts]
    try:
        out = CE.predict(pairs, activation_fn=torch.nn.Identity(), batch_size=16)
    except TypeError:
        out = CE.predict(pairs, activation_fct=torch.nn.Identity(), batch_size=16)
    return np.asarray(out, dtype=np.float64).reshape(-1)


def norm_ar(t):
    t = re.sub(r"[ؐ-ًؚ-ٰٟـ]", "", str(t or ""))
    t = re.sub(r"[أإآٱ]", "ا", t).replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", t)).strip()


def minmax(v):
    v = np.asarray(v, dtype=np.float64)
    lo, hi = v.min(), v.max()
    return np.zeros_like(v) if hi - lo <= 1e-12 else (v - lo) / (hi - lo + 1e-12)


_enc = {}


def encoder(label):
    if label not in _enc:
        _enc.clear(); torch.cuda.empty_cache() if DEV == "cuda" else None
        _enc[label] = SentenceTransformer(MODELS[label], device=DEV)
    return _enc[label]


def cosine(label, q, texts):
    m = encoder(label)
    e5 = label == "e5-large"
    qv = m.encode(["query: " + q] if e5 else [q], normalize_embeddings=e5)[0]
    dv = m.encode([("passage: " + t) if e5 else t for t in texts], normalize_embeddings=e5, batch_size=16)
    return (dv @ qv) / (np.linalg.norm(dv, axis=1) * np.linalg.norm(qv) + 1e-12)


def features(label, q, cands):
    texts = [c["text"] for c in cands]
    cos = cosine(label, q, texts)
    cross = 1 / (1 + np.exp(-np.clip(ce_logits(q, texts) / 2.5, -60, 60)))
    bert = np.clip(BS.score(texts, [q] * len(texts))[2].numpy(), 0, 1)
    return minmax(cos), minmax(cross), minmax(bert)


def rank(cands, f, w):
    s = w[0] * f[0] + w[1] * f[1] + w[2] * f[2]
    return [cands[i]["key"] for i in np.argsort(-s, kind="stable")]


def rrf(*lists, k0=60):
    sc = {}
    for lst in lists:
        for r, key in enumerate(lst, 1):
            sc[key] = sc.get(key, 0) + 1 / (k0 + r)
    return sorted(sc, key=lambda x: -sc[x])


def ir(keys, qrel, k=K):
    seen = set(); keys = [c for c in keys if not (c in seen or seen.add(c))]
    rels = [float(qrel.get(c, 0)) for c in keys]
    allr = [float(v) for v in qrel.values()]
    ideal = sorted(allr, reverse=True)[:k]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(rels[:k]))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    nrel = sum(x >= 1 for x in allr)
    top = rels[:k]
    mrr = next((1 / r for r, x in enumerate(rels, 1) if x >= 1), 0.0)
    hits, ap = 0, 0.0
    for r, x in enumerate(rels, 1):
        if x >= 1: hits += 1; ap += hits / r
    return {"precision@5": sum(x >= 1 for x in top) / max(1, len(top)),
            "recall@5": (sum(x >= 1 for x in top) / nrel) if nrel else None,
            "mrr": mrr, "map": (ap / nrel) if nrel else None,
            "ndcg@5": dcg / idcg if idcg else 0.0,
            "judged@5": sum(1 for c in keys[:k] if c in qrel) / max(1, min(k, len(keys)))}


def paired(a, b, n_boot=10000, n_perm=10000, seed=42):
    a, b = np.asarray(a), np.asarray(b); d = a - b
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    obs = abs(d.mean()); perm = sum(abs((d * rng.choice([-1, 1], len(d))).mean()) >= obs for _ in range(n_perm))
    try: pw = float(wilcoxon(a, b).pvalue)
    except ValueError: pw = 1.0
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "wilcoxon_p": pw, "perm_p": (perm + 1) / (n_perm + 1), "n": int(len(d))}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); m = len(ps); run = 0
    for rnk, i in enumerate(order):
        run = max(run, min(1, (m - rnk) * ps[i])); adj[i] = run
    return adj


RES = {}
for corpus, E in EXP["corpora"].items():
    qids = list(E["questions"])
    ann = list(E["annotators"].values())
    q_max = E["qrels_median_up"]
    q_min = {}
    for q in qids:
        keys = set(k.split("|", 1)[1] for a in ann for k in a if k.split("|", 1)[0] == q)
        q_min[q] = {c: min(a.get(f"{q}|{c}", 0) for a in ann) for c in keys}
    leak = {q: {c["key"] for lst in [E["bm25"][q]] + [E["dense"][m][q] for m in E["dense"]] for c in lst
                if norm_ar(E["questions"][q]) in norm_ar(c["text"])} for q in qids}
    variants = {"A_reference": (q_max, False), "B_min_aggregation": (q_min, False)}
    if corpus == "chifaa":
        variants["C_leak_removed"] = (q_max, True)
    per = {v: {} for v in variants}
    for label in E["dense"]:
        ck = f"{CKPT}/{corpus}__{label}.json"
        if os.path.isfile(ck):
            done = json.load(open(ck, encoding="utf-8"))
            for v in done:
                for s_, rows in done[v].items(): per[v].setdefault(s_, {}).update(rows)
            log(corpus, label, "déjà calculé, repris du point de reprise"); continue
        log(corpus, label, "début")
        part = {v: {} for v in variants}
        for q in qids:
            Q = E["questions"][q]
            for v, (qr, drop) in variants.items():
                dense = [c for c in E["dense"][label][q] if not (drop and c["key"] in leak[q])]
                bm = [c for c in E["bm25"][q] if not (drop and c["key"] in leak[q])]
                qrel = {c: g for c, g in qr[q].items() if not (drop and c in leak[q])}
                f = features(label, Q, dense)
                lists = {"dense": [c["key"] for c in dense],
                         "hybrid": rank(dense, f, (1/3, 1/3, 1/3)),
                         "cosine_only": rank(dense, f, (1, 0, 0)),
                         "cosine_cross": rank(dense, f, (.5, .5, 0)),
                         "cosine_bertscore": rank(dense, f, (.5, 0, .5)),
                         "rrf": rrf([c["key"] for c in bm], [c["key"] for c in dense])}
                if label == "e5-large":
                    union, seen = [], set()
                    for c in dense + bm:
                        if c["key"] not in seen: seen.add(c["key"]); union.append(c)
                    lists["union_bm25_e5_hybrid"] = rank(union, features(label, Q, union), (1/3, 1/3, 1/3))
                    part[v].setdefault("BM25|bm25", {})[q] = ir([c["key"] for c in bm], qrel)
                for m, lst in lists.items():
                    part[v].setdefault(f"{label}|{m}", {})[q] = ir(lst, qrel)
        json.dump(part, open(ck, "w", encoding="utf-8"), ensure_ascii=False)
        for v in part:
            for s_, rows in part[v].items(): per[v].setdefault(s_, {}).update(rows)
        log(corpus, label, "terminé")
    out = {"macro": {}, "stats": {}, "n_leaked_passages": sum(len(x) for x in leak.values())}
    for v in variants:
        out["macro"][v] = {s: {m: float(np.mean([r[m] for r in rows.values() if r[m] is not None]))
                               for m in ("precision@5", "recall@5", "mrr", "map", "ndcg@5", "judged@5")}
                           for s, rows in per[v].items()}
        comps = [("e5-large|hybrid", f"{o}|hybrid") for o in ("MiniLM-L12-v2", "mpnet-base-v2", "AraBERT")]
        comps += [(f"{l}|hybrid", f"{l}|dense") for l in MODELS]
        comps += [("e5-large|union_bm25_e5_hybrid", "BM25|bm25"), ("e5-large|union_bm25_e5_hybrid", "e5-large|rrf"),
                  ("e5-large|union_bm25_e5_hybrid", "e5-large|hybrid")]
        st = {}
        for x, y in comps:
            if x not in per[v] or y not in per[v]:
                continue
            st[f"{x} vs {y}"] = paired([per[v][x][q]["ndcg@5"] for q in qids], [per[v][y][q]["ndcg@5"] for q in qids])
        hp = holm([s["wilcoxon_p"] for s in st.values()])
        for s, h in zip(st.values(), hp): s["wilcoxon_p_holm"] = h
        out["stats"][v] = st
    RES[corpus] = out
    for v in variants:
        log(corpus, v, {s: round(m["ndcg@5"], 3) for s, m in out["macro"][v].items() if s.endswith(("hybrid", "bm25", "rrf"))})
json.dump(RES, open(DIR + "/resultats_colab_eval_humaine.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
log("✅ terminé :", DIR + "/resultats_colab_eval_humaine.json")
