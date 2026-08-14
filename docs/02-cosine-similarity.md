# 2. Cosine similarity via L2 normalization

Runnable example: [`bin/example_02_cosine_similarity.dart`](../bin/example_02_cosine_similarity.dart)

## The problem

Many embedding models (sentence transformers, CLIP, OpenAI's `text-
embedding-*`, ...) are trained so that **the angle** between two
vectors reflects semantic similarity — the *length* doesn't matter.
The right metric for those is **cosine similarity**:

$$
\cos(a, b) = \frac{a \cdot b}{\|a\| \cdot \|b\|}
$$

Ranges from `-1` (opposite) through `0` (unrelated) to `1` (identical
direction). Bigger is better.

But FAISS (and this library) only ship `L2` and `innerProduct`
metrics. There's no `Metric.cosine`. Why?

## The trick

If you **L2-normalize every vector** first — divide it by its own
length so it sits on the unit sphere — then:

$$
\|a\| = \|b\| = 1 \quad \Rightarrow \quad \cos(a, b) = a \cdot b
$$

Cosine collapses into plain inner product. So the FAISS-canonical way
to do cosine search is:

1. L2-normalize the whole database.
2. L2-normalize each query.
3. Use `Metric.innerProduct`.

```dart
final xb = ...;                          // your Float32List n*d
l2Normalize(xb, d);                      // in-place

final index = IndexFlat(d, metric: Metric.innerProduct);
index.add(xb);

final xq = ...;
l2Normalize(xq, d);                      // in-place
final result = index.search(xq, k: 5);
// result.distances are cosine similarities in [-1, 1]. Higher = better.
```

The helper `l2Normalize(xs, d)` lives in
[`preprocess.dart`](../lib/src/preprocess.dart) and processes an
`n*d` row-major buffer in place. Zero-length rows are left alone.

## Why this matters

If you skip normalization and use `Metric.l2` on unit-normalized
vectors, you'll still get a **valid ordering** — because on the unit
sphere squared-L2 and cosine are monotonically related:

$$
\|a - b\|^2 = 2 - 2 (a \cdot b) \quad \text{when } \|a\| = \|b\| = 1
$$

But if your embeddings are **not** unit-length (say raw model
outputs), skipping normalization means longer vectors dominate the
dot product and you'll ship a broken retrieval system. The example
in `bin/example_02_cosine_similarity.dart` demonstrates this failure
concretely.

## Next

[Chapter 3 — speed problem: k-means + IVF →](03-kmeans-and-ivf.md)
