# 4. Shrinking memory — Product Quantization

Runnable example: [`bin/example_04_pq_memory.dart`](../bin/example_04_pq_memory.dart)

## The problem

A raw `Float32List` stores each vector as `4 * d` bytes.
* 1M vectors × 128 dims × 4 bytes = **512 MB** just for the DB.
* 100M vectors × 768 dims × 4 bytes = **307 GB**. Doesn't fit in
  RAM. Doesn't fit in your credit card either.

Even IVF doesn't help here — IVF makes search faster but stores the
same uncompressed floats.

We need **compression** that keeps the vectors useful for
nearest-neighbour search.

## The idea: split the vector, quantize each piece

Naive quantization (round each float to 1 byte per dim) works OK but
plateaus around 4× compression before quality falls apart.

**Product Quantization (PQ)**, invented by Jégou & al. (2011) — one
of the core FAISS papers — is more clever:

1. Split each d-dim vector into `m` contiguous sub-vectors of size
   `d/m`.
2. For each sub-space, train a small k-means codebook of `2^nbits`
   centroids (usually `nbits = 8`, so 256 codewords).
3. Encode the vector as `m` bytes — one byte per sub-vector,
   pointing to the closest codeword in that sub-space's codebook.

Total storage per vector: `m` bytes. For d=128, m=16 → **16 bytes**
per vector (vs 512 raw). **32× compression**.

## ADC — Asymmetric Distance Computation

The neat trick: we don't have to decompress to search.

For each query `q`:
1. Precompute a `m × 256` lookup table where entry `(sub, c)` =
   `||q_sub - codeword(sub, c)||²`.
2. For each DB code (which is `m` bytes), sum `m` table lookups.

That's `m` lookups per DB vector — MUCH cheaper than `d`
floating-point multiplies. Search is fast AND memory-tiny.

## Using `IndexPQ` in this library

```dart
final pq = IndexPQ(d, m: 16, nbits: 8)
  ..train(xb)          // fits one k-means per subspace
  ..add(xb);           // encodes to m bytes per vector
final r = pq.search(xq, k: 10);
```

Constraints:
* `d` **must** be a multiple of `m`.
* Only `nbits = 8` is supported in this library (matches the FAISS
  common case; each subcode is one byte).

You can also drive the codec directly:

```dart
final quantizer = ProductQuantizer(d: d, m: 8);
quantizer.train(xb);
final codes = quantizer.encode(xb);     // Uint8List of length n*m
final approx = quantizer.decode(codes); // Float32List — lossy
```

## The quality trade-off

PQ throws information away. Two vectors that were slightly different
in the raw space may map to the **same** PQ code. So:

* Reconstruction error goes up.
* Recall goes down (some approximate 5-NN aren't the true 5-NN).

You control this with:
* **`m`** (more sub-quantizers → more codewords → less loss).
* **Distribution of your data** across sub-spaces. Real FAISS uses
  Optimized PQ (OPQ) — a learned rotation — to make sub-spaces more
  equally informative.

## When to reach for PQ

* You're memory-constrained (embedding models × millions of items).
* You accept ~90–95% recall to get 32×+ compression.
* You'll almost always combine PQ with IVF (next chapter) rather
  than using `IndexPQ` alone — because plain `IndexPQ` still scans
  every code sequentially.

## What you'll see in the example

The example builds a `d=64` dataset, prints the raw storage size, the
PQ-compressed size, the mean squared reconstruction error, and the
`IndexPQ` recall@10 vs the exact `IndexFlat` baseline.

## Next

[Chapter 5 — IVF + PQ together →](05-ivfpq-scale.md)
