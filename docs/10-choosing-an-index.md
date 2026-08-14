# 10. Choosing an index — cheat sheet

A distilled version of the FAISS wiki page
[*Guidelines to choose an index*](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index),
adapted for the subset implemented here.

## Ask yourself, in order

### 1. Do I need exact answers?

* **Yes** → `Flat`. Don't overthink it. Under ~100k vectors it's
  fine as a serving index too.
* **No, approximate is fine** → keep reading.

### 2. Is memory tight?

* **No, I have plenty of RAM** → `HNSW32` gives you the best
  recall / latency for reasonable dataset sizes (up to tens of
  millions of vectors).
* **Yes, I need compression** → keep reading.

### 3. How much compression do I need?

| Compression | Recall loss | Best pick                     |
|-------------|-------------|-------------------------------|
| 4×          | Tiny        | `SQ8`                         |
| 8-64×       | Moderate    | `IVF<nlist>,PQ<m>`            |
| 128×+       | Larger      | `IVF<nlist>,PQ<m>` w/ small `m` |

### 4. How many vectors?

| `n`             | Reasonable defaults          |
|-----------------|-------------------------------|
| < 10k           | `Flat` — brute force wins    |
| 10k – 100k      | `HNSW32` or `IVF100,Flat`    |
| 100k – 1M       | `IVF{sqrt-n·10},PQ{d/8}`     |
| 1M – 100M       | `IVF{sqrt-n·10},PQ{d/8}` w/ `nprobe = 32–128` |
| 100M+           | FAISS territory — you may need to shard or move to disk-based indexes we haven't implemented here |

### 5. What metric?

* Raw embeddings, magnitude matters → `Metric.l2`.
* Sentence-transformer / CLIP / OpenAI-style unit-norm embeddings →
  L2-normalize + `Metric.innerProduct`.

## Rules of thumb the FAISS docs bake in

* `nlist ≈ 10 · √n` for IVF.
* `nprobe ≈ 8` starts you off; sweep 1–64 to find your knee.
* `d` should be a multiple of `m` for PQ.
* Train PQ on **at least** `40 · 256` vectors per subspace; more is
  better.
* If your query pattern is very batched, brute-force can be
  competitive because it's cache-friendly — always measure.

## Copy-paste starting recipes

```dart
// Small dataset, prototype.
final idx = indexFactory(d, 'Flat');

// "I want the best recall my RAM can afford."
final idx = indexFactory(d, 'HNSW32');
(idx as IndexHNSWFlat).efSearch = 128;

// "I want cosine sim on OpenAI embeddings."
l2Normalize(xb, d);
final idx = indexFactory(d, 'Flat', metric: Metric.innerProduct);

// "I have a million-plus vectors and need memory savings."
final idx = indexFactory(d, 'IVF316,PQ${d ~/ 4}');
idx.train(xb);
idx.add(xb);
(idx as IndexIVFPQ).nprobe = 32;

// "Store user ids alongside vectors."
final idx = IndexIDMap(indexFactory(d, 'IVF100,Flat'));
idx.inner.train(xb);
idx.addWithIds(xb, ids);
```

## Beyond this library

This package implements the *core* of FAISS. Things the real FAISS
has that you'd have to build on top:

* GPU indexes.
* On-disk indexes for datasets that don't fit in RAM.
* Optimized PQ (OPQ) — a learned rotation before PQ.
* Additive quantizers (residual, local search).
* Range search on graph indexes.
* Multi-index quantizers.

But the concepts you've learned in these ten chapters transfer
directly. If you can build IVF + PQ + HNSW here, you can read the
FAISS source when you need one of the fancier tools.
