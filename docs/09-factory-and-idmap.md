# 9. User ids & the index factory

Runnable example: [`bin/example_09_factory_and_idmap.dart`](../bin/example_09_factory_and_idmap.dart)

## Problem 1: I don't want the index to number my vectors

By default, `IndexFlat.add(xb)` gives each added vector the next
sequential integer id (0, 1, 2, ...). If you want to attach your own
ids — a database primary key, a document hash, whatever — you use
`IndexIDMap`, exactly like FAISS's `IndexIDMap` wrapper.

```dart
final index = IndexIDMap(IndexFlat(d));
index.addWithIds(xb, [1001, 1002, 1003, ...]);   // your ids
final r = index.search(xq, k: 10);
r.labels;   // your ids, not 0..n-1
```

Ranges are supported: `addWithIds` accepts any 64-bit ints. Search
results have `-1` filler when fewer than `k` neighbours are found.

## Problem 2: I don't want to instantiate 6 different classes

Real projects want to sweep index types quickly. FAISS solves this
with the **index factory** — a tiny string DSL that describes the
whole pipeline. This library mirrors it:

```dart
Index a = indexFactory(d, 'Flat');
Index b = indexFactory(d, 'IVF100,Flat');
Index c = indexFactory(d, 'IVF100,PQ16');
Index e = indexFactory(d, 'PQ8');
Index f = indexFactory(d, 'HNSW32');
Index g = indexFactory(d, 'LSH64');
Index h = indexFactory(d, 'SQ8');
Index i = indexFactory(d, 'IDMap,Flat');    // wrap in ID map
```

The grammar is a strict subset of FAISS's:

| String              | Class                     |
|---------------------|---------------------------|
| `Flat`              | `IndexFlat`               |
| `SQ8`               | `IndexScalarQuantizer`    |
| `PQ<m>`             | `IndexPQ`                 |
| `LSH<nbits>`        | `IndexLSH`                |
| `HNSW<M>`           | `IndexHNSWFlat`           |
| `IVF<nlist>,Flat`   | `IndexIVFFlat`            |
| `IVF<nlist>,PQ<m>`  | `IndexIVFPQ`              |
| `IDMap,<inner>`     | wraps any of the above    |

You can pass `metric: Metric.innerProduct` too. Unknown descriptions
throw `ArgumentError`.

## What you'll see in the example

The example builds several factory strings, dumps their concrete
Dart types, and runs a small IVFPQ pipeline with 10-digit user ids
to prove the ids round-trip through search.

## Next

[Chapter 10 — choosing an index (cheat sheet) →](10-choosing-an-index.md)
