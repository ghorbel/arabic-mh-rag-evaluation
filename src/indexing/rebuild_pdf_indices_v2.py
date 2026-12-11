"""Reconstruit les 4 index PDF à l'identique (correctif v5, 2026-11-25).

Problème : les anciens index de C:\\projetbasepdf\\BASEPDF ne contiennent pas les
mêmes fichiers selon le modèle (MPNet 5 fichiers, MiniLM 10, AraBERT 11 dont un
en double, e5 11). Ce script reprend les 20 120 passages (texte + métadonnées +
identifiants) de l'index e5, le seul complet et sans doublon de fichier, et les
ré-encode avec chacun des 4 modèles dans C:\\projetbasepdf\\BASEPDF_v2\\<même nom>.
Le découpage est donc strictement identique pour les 4 modèles. L'encodage
passe par _create_hf_embeddings de appllm_directml.py (préfixe « passage: » et
normalisation pour e5). Les anciens index ne sont ni modifiés ni supprimés.

Reprise possible : les identifiants déjà présents ne sont pas ré-insérés.
Usage : ..\\venv\\Scripts\\python.exe rebuild_pdf_indices_v2.py
"""
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time

import numpy as np

# Options (pour la reconstruction de l'index e5 CHIFAA avec le préfixe « passage: ») :
#   --corpus chifaa --src <index source> --dst-root <dossier> --models e5-large --no-diag
def _opt(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default
CORPUS = _opt("--corpus", "pdf")
SRC = _opt("--src", r"C:\projetbasepdf\BASEPDF\dbpsye5large")
DST_ROOT = _opt("--dst-root", r"C:\projetbasepdf\BASEPDF_v2")
MODELS = [m for m in _opt("--models", "").split(",") if m]
DIAG = "--no-diag" not in sys.argv
LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_logs", f"rebuild_{CORPUS}_indices_v2.json")
BATCH = 256

_saved_argv = list(sys.argv)
sys.argv = [sys.argv[0]]  # le module lit sys.argv ; aucune option ici
import appllm_directml as A  # noqa: E402
sys.argv = _saved_argv
from langchain_chroma import Chroma  # noqa: E402


def read_source():
    c = sqlite3.connect(f"file:{SRC}/chroma.sqlite3?mode=ro", uri=True)
    rows = c.execute("select id, embedding_id from embeddings").fetchall()
    meta = {}
    for eid, key, sv, iv, fv, bv in c.execute(
            "select id, key, string_value, int_value, float_value, bool_value from embedding_metadata"):
        v = sv if sv is not None else (iv if iv is not None else (fv if fv is not None else bv))
        meta.setdefault(eid, {})[key] = v
    ids, texts, metas = [], [], []
    for rid, emb_id in rows:
        m = dict(meta.get(rid, {}))
        doc = m.pop("chroma:document", None)
        if doc is None:
            continue
        ids.append(emb_id)
        texts.append(doc)
        metas.append({k: v for k, v in m.items() if v is not None})
    return ids, texts, metas


def e5_prefix_diagnostic(index_dir, n=8):
    """Les vecteurs stockés de l'ancien index e5 ont-ils été calculés avec « passage: » ?"""
    tmp = tempfile.mkdtemp(prefix="diag_e5_")
    try:
        copy = os.path.join(tmp, "idx")
        shutil.copytree(index_dir, copy)
        import chromadb
        col = chromadb.PersistentClient(path=copy).get_collection("psychologie")
        got = col.get(limit=n, include=["documents", "embeddings"])
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("intfloat/multilingual-e5-large", device="cpu")
        stored = np.asarray(got["embeddings"], dtype=float)
        stored = stored / np.linalg.norm(stored, axis=1, keepdims=True)
        res = {}
        for label, pref in (("avec_passage", "passage: "), ("sans_prefixe", "")):
            v = st.encode([pref + d for d in got["documents"]], normalize_embeddings=True)
            res[label] = float(np.mean(np.sum(stored * v, axis=1)))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    t0 = time.time()
    report = {"source": SRC, "destination": DST_ROOT, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    ids, texts, metas = read_source()
    report["n_passages"] = len(ids)
    report["n_fichiers"] = len({m.get("source") for m in metas})
    print(f"{len(ids)} passages, {report['n_fichiers']} fichiers")
    if DIAG:
      try:
        report["diagnostic_prefixe_e5_pdf"] = e5_prefix_diagnostic(SRC)
        report["diagnostic_prefixe_e5_chifaa"] = e5_prefix_diagnostic(r"C:\projetbasepdf\BASECHIFAA\chifaae5large")
        print("diagnostic e5 :", report["diagnostic_prefixe_e5_pdf"], report["diagnostic_prefixe_e5_chifaa"])
      except Exception as e:
        report["diagnostic_erreur"] = repr(e)[:300]
        print("diagnostic e5 impossible :", e)
    report["index"] = {}
    for label, cfg in A.EMBEDDING_CORPORA[CORPUS].items():
        if MODELS and label not in MODELS:
            continue
        name = os.path.basename(cfg["chroma_path"])
        dst = os.path.join(DST_ROOT, name)
        os.makedirs(dst, exist_ok=True)
        emb = A._create_hf_embeddings(cfg["model_name"], A.DEVICE)
        db = Chroma(collection_name="psychologie", embedding_function=emb, persist_directory=dst)
        have = set(db.get(include=[])["ids"])
        todo = [i for i, x in enumerate(ids) if x not in have]
        print(f"[{label}] {len(have)} déjà présents, {len(todo)} à encoder -> {dst}")
        t1 = time.time()
        for b in range(0, len(todo), BATCH):
            sel = todo[b:b + BATCH]
            db.add_texts([texts[i] for i in sel], metadatas=[metas[i] for i in sel], ids=[ids[i] for i in sel])
            print(f"  [{label}] {min(b + BATCH, len(todo))}/{len(todo)}", flush=True)
        n = len(db.get(include=[])["ids"])
        report["index"][label] = {"dossier": dst, "n_passages": n, "duree_s": round(time.time() - t1)}
        assert n == len(ids), f"{label}: {n} != {len(ids)}"
        json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    report["duree_totale_s"] = round(time.time() - t0)
    report["termine"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    json.dump(report, open(LOG, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("✅ terminé", report["index"])


if __name__ == "__main__":
    main()
