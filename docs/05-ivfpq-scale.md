# 5. The classic: IVFADC (IVF + PQ)

Runnable example: [`bin/example_05_ivfpq_scale.dart`](../bin/example_05_ivfpq_scale.dart)

## The problem

* **Flat**: exact, but scans everything and stores everything.
* **IVF**: skips most of the DB, but still stores every vector
  uncompressed.
* **PQ**: 30×+ memory savings, but still scans every compressed code.

We want **both** wins: skip most of the DB, *and* store the vectors
you keep in compressed form.

## The idea

Combine them.

* Use a coarse IVF quantizer (k-means) to route each vector into a
  cell.
* Store the vector **as a PQ code of the residual**
  (`x - centroid_of_cell`), not the vector itself.

Encoding residuals rather than raw vectors matters because residuals
have much smaller variance — the coarse centroid already captures
most of the vector's magnitude. PQ then only has to model the little
correction, and the same number of bits gives higher fidelity.

## Search — a two-level ADC

For each query `q`:

1. **Probe** the `nprobe` closest coarse centroids.
2. For each probed cell `c`, form the **residualized query**
   `q_r = q - centroid[c]`.
3. Build the PQ lookup table for `q_r`.
4. Scan the cell's PQ codes; distance ≈
   `||q_r − decode(code)||²` = `||q − (centroid[c] + decoded_residual)||²`.

That last equality is why residual encoding "just works" for the
distance we care about: the sum of the coarse centroid plus the
decoded PQ residual is a full reconstruction of the original vector,
so the ADC distance to that reconstruction *is* an approximation of
the true distance to the original vector.

## In this library

```dart
final index = IndexIVFPQ(d, nlist: 100, m: 16)   // 100 cells, 16 bytes/vec
  ..train(xb)     // fits coarse k-means, then PQ on residuals
  ..add(xb);      // encodes every vector to (cell, 16-byte code)
index.nprobe = 8;
final r = index.search(xq, k: 10);
```

Or via the factory:

```dart
final idx = indexFactory(d, 'IVF100,PQ16') as IndexIVFPQ;
```

Under the hood the training is exactly what FAISS does in
`IndexIVFPQ::train_residual`:

1. Fit coarse quantizer on `xb`.
2. Compute residuals `r_i = x_i - centroid_of(x_i)`.
3. Fit PQ on the residuals.

## Why IVFPQ is *the* workhorse of large-scale search

For a million vectors of d=128:

|          | Storage per vec | Search cost per query           |
|----------|-----------------|---------------------------------|
| Flat     | 512 B           | scan 1M × 128 mult              |
| IVF, np=8 | 512 B           | scan ~80k × 128 mult            |
| PQ8      | 8 B             | scan 1M × 8 table lookups       |
| **IVF, PQ8 (np=8)** | **8 B**  | **scan ~80k × 8 lookups**    |

Two orders of magnitude smaller RAM footprint AND two orders of
magnitude fewer operations, at the cost of ~5-10% recall. That's
why almost every production ANN system built in the last decade uses
some flavour of this pattern.

## Tuning cheat sheet

| Knob    | Bigger → …                              | FAISS default guide           |
|---------|-----------------------------------------|-------------------------------|
| `nlist` | Finer partitions, less work per probe   | `C · √n`, `C ≈ 10`            |
| `nprobe`| Higher recall, slower search            | 8–64 typical                  |
| `m`     | Higher recall, more memory              | `d / 4` or `d / 8` typical    |
| `nbits` | Higher recall, more memory              | 8 (this lib supports 8 only)  |

## What you'll see in the example

The example scales to `n = 40 000` and compares:

* `IndexFlat` — 100% recall baseline.
* `IVF100,PQ8` at several `nprobe` values — the recall / speed /
  memory triangle.

It also prints the memory saved vs `Flat` in megabytes.

## Next

[Chapter 6 — cheap compression: SQ8 →](06-scalar-quantization.md)
