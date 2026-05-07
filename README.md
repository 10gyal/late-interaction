# Latent Interaction

Small retrieval experiments comparing single-vector embedding search with late-interaction ColBERT-style scoring on BEIR SciFact.

## Experiments

Both experiments evaluate retrieval on `beir/scifact/test` and report:

- MRR
- nDCG@10
- recall@10
- recall@100

`single_vector/run.py` encodes each document and query into one dense vector, then searches with FAISS inner product.

`colbert/run.py` encodes documents and queries as token-level vectors, then scores candidates with ColBERT MaxSim late interaction. Set `LIMIT` to run on a smaller prefix of the dataset.

![Retrieval metrics by model](metrics.png)

## Setup

```bash
uv sync
```

## Run

Single-vector baseline:

```bash
uv run python single_vector/run.py
```

Late-interaction baseline:

```bash
uv run python colbert/run.py
```

Limit the ColBERT run for a faster smoke test:

```bash
LIMIT=200 uv run python colbert/run.py
```

Plot collected metrics:

```bash
uv run python plot_metrics.py
```