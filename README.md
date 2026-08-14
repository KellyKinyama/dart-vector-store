A pure-Dart port of the core concepts from the
[FAISS wiki](https://github.com/facebookresearch/faiss/wiki/):
exact & approximate nearest-neighbour indexes over dense float
vectors — Flat, IVF, PQ, IVFPQ, LSH, HNSW, SQ8 — plus an index
factory and the usual FAISS distance metrics.

## New to vector search?

Start with the beginner-friendly tutorial in [`docs/`](docs/README.md).
It walks through each concept problem-first (what pain does it
solve?) and pairs every chapter with a runnable example in
[`bin/`](bin/):

```bash
dart pub get
dart run bin/example_01_flat_search.dart
dart run bin/example_03_ivf_speed.dart
dart run bin/example_08_hnsw_graph.dart
```

## Quick tour

```dart
import 'package:dart_vector_store/dart_vector_store.dart';

// Exact search — ground truth for tuning approximate indexes.
final flat = IndexFlat(d)..add(xb);
final truth = flat.search(xq, 10);

// Approximate — the classic FAISS pipeline for large data.
final ivfpq = indexFactory(d, 'IVF100,PQ8') as IndexIVFPQ
  ..train(xb)
  ..add(xb)
  ..nprobe = 16;
final result = ivfpq.search(xq, 10);

// Graph-based — highest recall/latency in RAM.
final hnsw = IndexHNSWFlat(d, M: 32, efConstruction: 200, efSearch: 128)
  ..add(xb);

// Cosine similarity via L2 normalization.
l2Normalize(xb, d);
final cosine = IndexFlat(d, metric: Metric.innerProduct)..add(xb);
```

## Layout

```
lib/dart_vector_store.dart   public API
lib/src/                     one file per concept
docs/                        step-by-step tutorial
bin/                         runnable examples (one per chapter)
test/                        recall-vs-Flat unit tests
```
