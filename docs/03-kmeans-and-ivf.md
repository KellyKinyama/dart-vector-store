# 3. Making it fast — k-means + IVF

Runnable example: [`bin/example_03_ivf_speed.dart`](../bin/example_03_ivf_speed.dart)

## The problem

`IndexFlat` scans every DB vector for every query. That's `O(nq * n *
d)` — brutal at scale. On a million vectors of dim 128 it's ~128
million multiplies **per query**.

We want an index whose search cost grows sub-linearly with `n`.

## The idea: don't look at parts of the DB you don't need to

If we can quickly figure out "the answer is definitely not in region
X", we can skip most of the database. That means: **partition** the
space up front, and at query time only look inside the partition(s)
where the query lands.

## k-means as a partitioner

**k-means** takes your vectors and produces `k` **centroids** — points
whose Voronoi cells cover the space. Every DB vector gets assigned to
its closest centroid.

Think of it as "clustering the database" — points that are close in
d-dim space end up in the same cluster.

This library exposes the primitive directly:

```dart
final km = Kmeans(d: d, k: 100, niter: 25)..train(xb);
km.centroids;             // Float32List of length 100 * d
km.assign(vector);        // 0..k-1
```

k-means uses:
* **k-means++ init** for good starting centroids (much better than
  random init on real data).
* **Lloyd's iterations** — assign, average, repeat.
* **Empty-cluster stealing** — if a centroid attracts nobody, we
  jitter-clone it from the fattest cluster.

## IVF: the "inverted file"

FAISS's `IndexIVFFlat` is k-means + one extra layer of bookkeeping:

* For each centroid, keep an **inverted list** of every DB vector
  assigned to that cell.
* At query time:
  1. Find the `nprobe` centroids closest to the query.
  2. Concatenate their inverted lists.
  3. Brute-force those (much smaller) lists.

If `nprobe = 1`, we scan just `n / nlist` vectors — huge speedup. If
`nprobe = nlist`, we scan everything — same as `IndexFlat`.

The knob you tune is `nprobe`. Larger `nprobe` → higher recall,
slower search.

```dart
final ivf = IndexIVFFlat(d, nlist: 100)
  ..train(xb)                // one-shot k-means fit
  ..add(xb);                 // routes each vector into its cell
ivf.nprobe = 8;              // tune per query
final r = ivf.search(xq, k: 10);
```

**FAISS rule of thumb**: `nlist ≈ C · √n` with `C ≈ 10`. So 100
centroids for 100k vectors, 300 for 1M, etc.

## Failure mode: the "true NN in a different cell" case

Sometimes the query is very close to a Voronoi boundary and its true
nearest neighbour lives in a **different** cell. If we only probe
`nprobe = 1`, we miss it. That's why real FAISS deployments use
`nprobe` between 8 and 64 — enough to almost always pick up the true
NN's cell.

## What you'll see in the example

The example builds a 20 000-vector index and reports, side by side:

* `IndexFlat` — full scan, 100% recall (baseline).
* `IndexIVFFlat` at `nprobe = 1, 4, 16, 32`.

You'll see recall climb toward 1.0 as `nprobe` grows and the number
of vectors scanned climbs with it. The **speedup vs Flat** shows
directly on the wall-clock output.

## Next

[Chapter 4 — shrinking memory: Product Quantization →](04-product-quantization.md)
