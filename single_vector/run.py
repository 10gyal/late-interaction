import json
import math
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ir_datasets
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss

MODEL_NAME = "pritamdeka/S-PubMedBert-MS-MARCO-SCIFACT"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 256
HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = ROOT / "metrics.json"
CACHE = HERE / "cache"
MODEL_CACHE_KEY = MODEL_NAME.replace("/", "__")
DOC_VECS_PATH = CACHE / f"{MODEL_CACHE_KEY}_doc_vecs.npy"
Q_VECS_PATH = CACHE / f"{MODEL_CACHE_KEY}_q_vecs.npy"


def write_metrics(record):
    records = []
    if OUT.exists():
        text = OUT.read_text().strip()
        if text:
            existing = json.loads(text)
            records = existing if isinstance(existing, list) else [existing]
    records.append(record)
    OUT.write_text(json.dumps(records, indent=2) + "\n")


def main():
    print(f"device={DEVICE} batch={BATCH}", flush=True)
    ds = ir_datasets.load("beir/scifact/test")
    docs = list(ds.docs_iter())
    queries = list(ds.queries_iter())
    qrels = {}
    for qr in ds.qrels_iter():
        if qr.relevance > 0:
            qrels.setdefault(qr.query_id, set()).add(qr.doc_id)

    doc_ids = [d.doc_id for d in docs]
    doc_texts = [(d.title + ". " + d.text).strip() for d in docs]
    query_texts = [q.text for q in queries]
    query_ids = [q.query_id for q in queries]

    CACHE.mkdir(exist_ok=True)

    model = None
    if not DOC_VECS_PATH.exists() or not Q_VECS_PATH.exists():
        print(f"loading model {MODEL_NAME}", flush=True)
        model = SentenceTransformer(MODEL_NAME, device=DEVICE)

    if DOC_VECS_PATH.exists():
        print(f"loading cached doc vecs from {DOC_VECS_PATH}", flush=True)
        doc_vecs = np.load(DOC_VECS_PATH)
    else:
        doc_vecs = model.encode(
            doc_texts,
            batch_size=BATCH,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(DOC_VECS_PATH, doc_vecs)

    if Q_VECS_PATH.exists():
        print(f"loading cached q vecs from {Q_VECS_PATH}", flush=True)
        q_vecs = np.load(Q_VECS_PATH)
    else:
        q_vecs = model.encode(
            query_texts,
            batch_size=BATCH,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        np.save(Q_VECS_PATH, q_vecs)

    print("building index", flush=True)
    dv = np.ascontiguousarray(doc_vecs, dtype=np.float32)
    qv = np.ascontiguousarray(q_vecs, dtype=np.float32)
    index = faiss.IndexFlatIP(dv.shape[1])
    index.add(dv)
    print(f"index size={index.ntotal}", flush=True)
    k = 100
    _, top_idx = index.search(qv, k)
    print("search done", flush=True)

    mrr = 0.0
    r10 = 0.0
    r100 = 0.0
    ndcg10 = 0.0
    n = 0
    for qid, idxs in zip(query_ids, top_idx):
        rel = qrels.get(qid)
        if not rel:
            continue
        n += 1
        retrieved = [doc_ids[i] for i in idxs]
        rr = 0.0
        for rank, did in enumerate(retrieved, 1):
            if did in rel:
                rr = 1.0 / rank
                break
        mrr += rr
        hits10 = sum(1 for d in retrieved[:10] if d in rel)
        hits100 = sum(1 for d in retrieved[:100] if d in rel)
        r10 += hits10 / len(rel)
        r100 += hits100 / len(rel)
        dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank, did in enumerate(retrieved[:10], 1)
            if did in rel
        )
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), 10) + 1))
        ndcg10 += dcg / idcg

    metrics = {
        "type": "single_vector",
        "model_name": MODEL_NAME,
        "num_queries": n,
        "MRR": mrr / n,
        "nDCG@10": ndcg10 / n,
        "recall@10": r10 / n,
        "recall@100": r100 / n,
    }
    print(json.dumps(metrics, indent=2))
    write_metrics(metrics)


if __name__ == "__main__":
    main()
