# 6. Cheap compression — Scalar Quantization (SQ8)

Runnable example: [`bin/example_06_sq8_memory.dart`](../bin/example_06_sq8_memory.dart)

## The problem

PQ is powerful but has overhead — you must train a codebook per
sub-space, and choosing `m` requires thought.

Sometimes you just want the **simplest possible** 4× compression
that doesn't hurt recall much. No k-means, no sub-spaces, just:
"store each float as a byte."

## The idea: per-dimension linear range

For each dimension `j` independently:

1. On training data, find `vmin[j] = min` and `vmax[j] = max` across
   all vectors.
2. Encode a value `x` as an 8-bit integer:

$$
\text{code}(x_j) = \left\lfloor 255 \cdot \frac{x_j - \text{vmin}[j]}{\text{vmax}[j] - \text{vmin}[j]} \right\rfloor
$$

3. Decode by inverting the formula.

That's **`SQ8`** — the FAISS `IndexScalarQuantizer(QT_8bit)`. Storage
becomes `d` bytes per vector (vs `4d` for raw), a **4× reduction**,
with typically < 2% recall loss on natural embeddings.

## Using it

```dart
final sq = IndexScalarQuantizer(d)
  ..train(xb)      // learns per-dim vmin/vmax
  ..add(xb);       // encodes to d bytes per vector
final r = sq.search(xq, k: 10);
```

Search decodes each candidate on the fly and runs exact squared-L2
comparison — so the answer's distance is measured against the
*decoded* vector, not against the original. That's the source of the
small recall dip.

## SQ8 vs PQ — when to use which

| Question                                   | Answer     |
|--------------------------------------------|------------|
| Do I have training data?                   | Both need some |
| I want ≥ 8× compression                    | PQ         |
| I want 4× compression with 1-2% loss       | SQ8        |
| I'm memory-constrained on 100M+ vectors    | PQ         |
| I want the simplest thing that just works  | SQ8        |

SQ8 is often the right *first thing to try* when memory is tight —
it's near-drop-in and works with any subsequent index (you can put
it inside an IVF too, though this library doesn't expose that combo
directly).

## What you'll see in the example

The example prints:

* Raw storage size vs SQ8 storage size (in bytes).
* Recall@10 vs the exact baseline.
* Both should show that SQ8 is a near-free win on natural data.

## Next

[Chapter 7 — binary hashing: LSH →](07-lsh.md)
