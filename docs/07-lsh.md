# 7. Binary hashing — LSH

Runnable example: [`bin/example_07_lsh_hamming.dart`](../bin/example_07_lsh_hamming.dart)

## The problem

We want the **cheapest possible per-vector representation**, and the
**fastest possible per-pair comparison**, at any cost in accuracy.

Common uses:
* Approximate near-duplicate detection.
* Very-first-pass filtering before a more expensive re-ranker.
* Anywhere `int` XOR + popcount is orders of magnitude cheaper than
  a float dot product.

## The idea

**Locality-Sensitive Hashing (LSH)** with random projections turns a
`d`-dim float vector into an `nbits`-bit binary code:

1. Sample `nbits` random Gaussian hyperplanes — an
   `nbits × d` matrix `R`.
2. For each vector `v`, compute `R @ v` and take the **sign**:
   bit `i` = 1 if `<r_i, v>` > 0, else 0.

Similar vectors (close in cosine terms) tend to end up on the same
side of most hyperplanes → their codes have small **Hamming
distance** (number of differing bits).

Storage: `nbits / 8` bytes per vector. For 64 bits — **8 bytes**,
regardless of `d`. Search is XOR + popcount over 8 bytes, which on
modern CPUs is essentially free.

## In this library

```dart
final lsh = IndexLSH(d, nbits: 128)
  ..add(xb);                // no train step needed
final r = lsh.search(xq, k: 10);
// r.distances holds Hamming distances (integers cast to double).
```

You can pick `nbits` freely; typical values are 64, 128, or `2*d`.
More bits = better discrimination = more memory. Because bits are
packed into bytes, `nbits` rounds up to the next multiple of 8 in
storage.

## What LSH can and can't do

**Good at:** cluster identity. "Which of these DB items sits in the
same rough neighbourhood as my query?" Great as a **filter**.

**Bad at:** ranking within a neighbourhood. If your query and 100 DB
vectors all live in the same tight cluster, they'll all hash to
codes with tiny Hamming distance from the query — and picking the
"top 5" among them is essentially random.

That's why recall@k with LSH is often much lower than IVF/PQ/HNSW on
clean clustered data. It's not a bug; it's a fundamental property
of sign-projection hashing.

**Real FAISS use case**: two-stage retrieval — LSH filters the
database down to a few thousand candidates, then a proper index (or
even Flat) re-ranks them.

## What you'll see in the example

The example shows:

* Encoding cost — how tiny the codes are (in bytes).
* Hamming distances between related vs unrelated pairs.
* Recall@k as `nbits` grows from 32 to 512.

The recall curve makes the "cluster identity, not ranking" property
concrete.

## Next

[Chapter 8 — graph search: HNSW →](08-hnsw.md)
