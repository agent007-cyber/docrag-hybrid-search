# Retrieval evaluation

Copy `queries.example.jsonl` to `queries.jsonl` and replace the examples with
questions whose expected source files you have labelled by hand. Then compare
retrieval methods against the same dataset:

```powershell
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method dense --output evaluation/results-dense.json
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method sparse --output evaluation/results-sparse.json
python -m scripts.evaluate_retrieval evaluation/queries.jsonl --method hybrid --output evaluation/results-hybrid.json
```

The report includes hit rate, source recall, mean reciprocal rank, latency, and
per-query rankings. Do not publish the example file as if it were a measured
benchmark; meaningful results require labels for your own documents.
