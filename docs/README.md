# Learning `dart_vector_store`

A short, beginner-friendly tour of the FAISS concepts implemented in
this package. Read the chapters in order — each one describes **the
problem** first, then **the FAISS-style solution** that this library
gives you. Every chapter has a matching runnable example in
[`../bin/`](../bin/).

| # | Chapter | Runnable example |
|---|---------|------------------|
| 0 | [What is vector search?](00-what-is-vector-search.md) | — |
| 1 | [Exact search & distance metrics](01-flat-and-metrics.md) | [`example_01_flat_search.dart`](../bin/example_01_flat_search.dart) |
| 2 | [Cosine similarity via normalization](02-cosine-similarity.md) | [`example_02_cosine_similarity.dart`](../bin/example_02_cosine_similarity.dart) |
| 3 | [Making it fast: k-means + IVF](03-kmeans-and-ivf.md) | [`example_03_ivf_speed.dart`](../bin/example_03_ivf_speed.dart) |
| 4 | [Shrinking memory: Product Quantization](04-product-quantization.md) | [`example_04_pq_memory.dart`](../bin/example_04_pq_memory.dart) |
| 5 | [The classic: IVFADC (IVF + PQ)](05-ivfpq-scale.md) | [`example_05_ivfpq_scale.dart`](../bin/example_05_ivfpq_scale.dart) |
| 6 | [Cheap compression: SQ8](06-scalar-quantization.md) | [`example_06_sq8_memory.dart`](../bin/example_06_sq8_memory.dart) |
| 7 | [Binary hashing: LSH](07-lsh.md) | [`example_07_lsh_hamming.dart`](../bin/example_07_lsh_hamming.dart) |
| 8 | [Graph search: HNSW](08-hnsw.md) | [`example_08_hnsw_graph.dart`](../bin/example_08_hnsw_graph.dart) |
| 9 | [User ids & the index factory](09-factory-and-idmap.md) | [`example_09_factory_and_idmap.dart`](../bin/example_09_factory_and_idmap.dart) |
| — | [Choosing an index (cheat sheet)](10-choosing-an-index.md) | — |
| 11 | [Retrieval-Augmented Generation (RAG)](11-rag.md) | [`example_10_rag_basics.dart`](../bin/example_10_rag_basics.dart) · [`example_11_rag_pipeline.dart`](../bin/example_11_rag_pipeline.dart) · [`example_12_rag_chat.dart`](../bin/example_12_rag_chat.dart) |

## Running the examples

From the project root:

```bash
dart pub get
dart run bin/example_01_flat_search.dart
```

Each example prints a **Problem** section that shows the pain, then a
**Solution** section that fixes it, so you can see the trade-off in
concrete numbers rather than just reading about it.
