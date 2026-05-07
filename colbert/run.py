import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ir_datasets
import torch
from pylate import __version__ as PYLATE_VERSION
from pylate.models import ColBERT
from pylate.scores import colbert_scores

MODEL = "lightonai/colbertv2.0"
DATASET = "beir/scifact/test"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
BATCH = 128
LIMIT = int(os.environ.get("LIMIT", "0"))
LOCAL_FILES_ONLY = os.environ.get("LOCAL_FILES_ONLY", "0").lower() in {
    "1",
    "true",
    "yes",
}
HERE = Path(__file__).parent
ROOT = HERE.parent
RUN_SUFFIX = f"_limit_{LIMIT}" if LIMIT else ""
MODEL_TAG = MODEL.replace("/", "__")
OUT = ROOT / "metrics.json"
CACHE = HERE / f"cache{RUN_SUFFIX}" / MODEL_TAG
DOC_VECS_PATH = CACHE / "doc_vecs.pt"
Q_VECS_PATH = CACHE / "q_vecs.pt"
VEC_META_PATH = CACHE / "embeddings_metadata.json"
SCORE_BATCH = int(os.environ.get("SCORE_BATCH", "512"))


def stable_hash(values):
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def load_json(path):
    if not path.exists():
        return None
    text = path.read_text().strip()
    return json.loads(text) if text else None


def write_metrics(record):
    records = []
    if OUT.exists():
        text = OUT.read_text().strip()
        if text:
            existing = json.loads(text)
            records = existing if isinstance(existing, list) else [existing]
    records.append(record)
    OUT.write_text(json.dumps(records, indent=2) + "\n")


def model_metadata(model, doc_ids, query_ids):
    return {
        "schema": 1,
        "dataset": DATASET,
        "limit": LIMIT or None,
        "model": MODEL,
        "pylate_version": PYLATE_VERSION,
        "doc_count": len(doc_ids),
        "query_count": len(query_ids),
        "doc_ids_hash": stable_hash(doc_ids),
        "query_ids_hash": stable_hash(query_ids),
        "encode": {
            "normalize_embeddings": True,
            "pool_factor": 1,
            "protected_tokens": 1,
            "query_prefix": model.query_prefix,
            "document_prefix": model.document_prefix,
            "query_length": model.query_length,
            "document_length": model.document_length,
            "do_query_expansion": model.do_query_expansion,
            "attend_to_expansion_tokens": model.attend_to_expansion_tokens,
            "skiplist_words": model.skiplist_words,
        },
    }


def load_or_encode_embeddings(model, doc_texts, query_texts, metadata):
    cached_metadata = load_json(VEC_META_PATH)
    cache_is_current = (
        DOC_VECS_PATH.exists() and Q_VECS_PATH.exists() and cached_metadata == metadata
    )

    if cache_is_current:
        print(f"loading cached doc vecs from {DOC_VECS_PATH}", flush=True)
        doc_vecs = torch.load(DOC_VECS_PATH, weights_only=False)
        print(f"loading cached q vecs from {Q_VECS_PATH}", flush=True)
        q_vecs = torch.load(Q_VECS_PATH, weights_only=False)
        return doc_vecs, q_vecs

    print("encoding docs", flush=True)
    doc_vecs = model.encode(
        doc_texts,
        batch_size=BATCH,
        is_query=False,
        convert_to_tensor=False,
        convert_to_numpy=False,
        show_progress_bar=True,
    )
    doc_vecs = [v.cpu() for v in doc_vecs]
    torch.save(doc_vecs, DOC_VECS_PATH)

    print("encoding queries", flush=True)
    q_vecs = model.encode(
        query_texts,
        batch_size=BATCH,
        is_query=True,
        convert_to_tensor=False,
        convert_to_numpy=False,
        show_progress_bar=True,
    )
    q_vecs = [v.cpu() for v in q_vecs]
    torch.save(q_vecs, Q_VECS_PATH)
    VEC_META_PATH.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return doc_vecs, q_vecs


def top_k_exact(query_vec, doc_vecs, k):
    scores = []
    for start in range(0, len(doc_vecs), SCORE_BATCH):
        doc_batch = torch.nn.utils.rnn.pad_sequence(
            doc_vecs[start : start + SCORE_BATCH],
            batch_first=True,
            padding_value=0.0,
        )
        batch_scores = colbert_scores(
            queries_embeddings=query_vec.unsqueeze(0),
            documents_embeddings=doc_batch,
        )[0]
        scores.append(batch_scores.cpu())

    all_scores = torch.cat(scores)
    top_scores, top_indices = torch.topk(all_scores, k=min(k, all_scores.shape[0]))
    return zip(top_indices.tolist(), top_scores.tolist())


def main():
    print(
        f"device={DEVICE} batch={BATCH} model={MODEL} limit={LIMIT or 'all'}",
        flush=True,
    )
    ds = ir_datasets.load(DATASET)
    docs = list(ds.docs_iter())
    queries = list(ds.queries_iter())
    if LIMIT:
        docs = docs[:LIMIT]
        queries = queries[:LIMIT]

    doc_ids = [d.doc_id for d in docs]
    doc_texts = [(d.title + ". " + d.text).strip() for d in docs]
    query_texts = [q.text for q in queries]
    query_ids = [q.query_id for q in queries]
    doc_id_set = set(doc_ids)
    query_id_set = set(query_ids)
    qrels = {}
    for qr in ds.qrels_iter():
        if qr.relevance > 0 and qr.query_id in query_id_set and qr.doc_id in doc_id_set:
            qrels.setdefault(qr.query_id, set()).add(qr.doc_id)

    CACHE.mkdir(parents=True, exist_ok=True)
    model = ColBERT(
        model_name_or_path=MODEL,
        device=DEVICE,
        local_files_only=LOCAL_FILES_ONLY,
    )
    metadata = model_metadata(model, doc_ids, query_ids)
    doc_vecs, q_vecs = load_or_encode_embeddings(
        model=model,
        doc_texts=doc_texts,
        query_texts=query_texts,
        metadata=metadata,
    )

    print(f"scoring exact MaxSim score_batch={SCORE_BATCH}", flush=True)
    k = min(100, len(doc_ids))

    mrr = 0.0
    r10 = 0.0
    r100 = 0.0
    ndcg10 = 0.0
    n = 0
    for qid, query_vec in zip(query_ids, q_vecs):
        rel = qrels.get(qid)
        if not rel:
            continue
        n += 1
        retrieved = [doc_ids[i] for i, _ in top_k_exact(query_vec, doc_vecs, k)]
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

    if n == 0:
        raise RuntimeError(
            "No queries have relevant documents in the evaluated corpus."
        )

    metrics = {
        "type": "colbert",
        "model": MODEL,
        "limit": LIMIT or None,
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
