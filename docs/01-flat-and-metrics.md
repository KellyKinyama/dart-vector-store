# 1. Exact search & distance metrics

Runnable example: [`bin/example_01_flat_search.dart`](../bin/example_01_flat_search.dart)

## The problem

You have `n` vectors of dimension `d`, and a query vector `q`. Return
the `k` database vectors closest to `q`.

But **closest** under what definition? "Closer" only means something
once we pick a **distance metric**.

## The two metrics you'll use 99% of the time

### L2 (squared Euclidean distance)

$$
d_{L2}(a, b) = \sum_{i=1}^{d} (a_i - b_i)^2
$$

**Smaller = closer.** This is the default in FAISS and in this
library. Good for embeddings whose magnitude is meaningful (e.g. raw
image features).

### Inner Product (dot product)

$$
d_{IP}(a, b) = \sum_{i=1}^{d} a_i \cdot b_i
$$

**Larger = closer.** Common for maximum-inner-product search (MIPS)
and — with a small trick, see [chapter 2](02-cosine-similarity.md)
— for cosine similarity.

In this library:

```dart
final flat = IndexFlat(d);                        // Metric.l2 by default
final flatIP = IndexFlat(d, metric: Metric.innerProduct);
```

## The simplest solution: `IndexFlat` — exact brute force

`IndexFlat` stores every vector uncompressed and, for each query,
scans **all of them**. It's slow at scale but it's:

* **100% accurate** — this is the definition of "correct" against
  which every other index measures its recall.
* **Deterministic** — no training, no randomness.
* **Cheap in code** — a few lines of dot-product loop.

You'll always use `IndexFlat` as your **ground truth** while tuning
faster indexes.

```dart
final index = IndexFlat(d);
index.add(database);            // Float32List of length n*d
final result = index.search(queries, k: 10);
result.labels;                  // Int32List of length nq*k
result.distances;               // Float32List of length nq*k
```

## Data layout: why `Float32List`?

Everywhere in this library, vectors are passed as row-major
`Float32List` of length `n * d`. Not `List<List<double>>`. Two
reasons:

1. **Speed** — the search inner loop iterates a contiguous typed
   array; the VM keeps values in float registers.
2. **Compatibility** — this is exactly how FAISS lays out its
   `xb` / `xq` buffers in Python/C++.

So `vectors[i]` in normal Dart-speak is stored at
`data[i*d .. i*d + d]` in the flat buffer. Use
`Float32List.sublistView(data, i*d, (i+1)*d)` to get a zero-copy view
of vector `i`.

## What you'll see in the example

The example prints:

* Ground-truth top-3 neighbours of a query.
* The exact distances.
* Confirmation that searching for a vector already in the index
  returns that vector as the 1-NN with distance 0.

## Next

[Chapter 2 — cosine similarity via L2 normalization →](02-cosine-similarity.md)
