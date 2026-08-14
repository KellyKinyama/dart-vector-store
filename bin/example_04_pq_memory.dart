/// Chapter 4 — Product Quantization for memory savings.
///
/// See `docs/04-product-quantization.md`.
///
///  * PROBLEM: Float32 vectors are big. n=100 000 × d=64 = 25.6 MB
///    of raw floats. Multiply by hundreds of millions of docs and
///    you can't fit the index in RAM.
///  * SOLUTION: [ProductQuantizer] splits each vector into m
///    sub-vectors, runs one k-means per sub-space, and stores each
///    vector as m bytes. [IndexPQ] wraps this with ADC search.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dart_vector_store/dart_vector_store.dart';

Float32List _clusters({
  required int n,
  required int d,
  required int nClusters,
  required int seed,
}) {
  final rng = math.Random(seed);
  final centers = Float32List(nClusters * d);
  for (var i = 0; i < centers.length; i++) {
    centers[i] = (rng.nextDouble() - 0.5) * 10.0;
  }
  final xs = Float32List(n * d);
  for (var i = 0; i < n; i++) {
    final c = rng.nextInt(nClusters);
    for (var j = 0; j < d; j++) {
      xs[i * d + j] = centers[c * d + j] + (rng.nextDouble() - 0.5);
    }
  }
  return xs;
}

double _recall(SearchResult approx, SearchResult truth, int k) {
  var hits = 0;
  for (var q = 0; q < truth.nq; q++) {
    final gt = <int>{for (var i = 0; i < k; i++) truth.labels[q * truth.k + i]};
    for (var i = 0; i < k; i++) {
      final id = approx.labels[q * approx.k + i];
      if (id >= 0 && gt.contains(id)) hits++;
    }
  }
  return hits / (truth.nq * k);
}

void main() {
  const d = 64;
  const n = 5000;
  const nq = 100;
  const k = 10;

  final xb = _clusters(n: n, d: d, nClusters: 30, seed: 42);
  final xq = _clusters(n: nq, d: d, nClusters: 30, seed: 7);

  print('== PROBLEM =================================================');
  final rawBytes = n * d * 4;
  print('Raw storage for $n vectors × dim $d in Float32:');
  print(
    '  = $n × $d × 4 bytes = $rawBytes bytes '
    '(${(rawBytes / 1024).toStringAsFixed(1)} KB)',
  );
  print('Scale that to 100M vectors and you need ~25 GB. Ouch.');
  print('');

  print('== SOLUTION 1: ProductQuantizer as a pure codec ============');
  final pq = ProductQuantizer(d: d, m: 8);
  pq.train(xb);
  final codes = pq.encode(xb);
  final pqBytes = codes.length;
  print(
    'PQ with m=8 → $pqBytes bytes '
    '(${(pqBytes / 1024).toStringAsFixed(1)} KB)',
  );
  print(
    '  Compression ratio: '
    '${(rawBytes / pqBytes).toStringAsFixed(1)}×',
  );

  final reconstructed = pq.decode(codes);
  var mse = 0.0;
  for (var i = 0; i < xb.length; i++) {
    final diff = xb[i] - reconstructed[i];
    mse += diff * diff;
  }
  mse /= n;
  print(
    '  Mean squared reconstruction error per vector: '
    '${mse.toStringAsFixed(3)}',
  );
  print('');

  print('== SOLUTION 2: IndexPQ — search over codes with ADC ========');
  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, k);

  final pqIndex = IndexPQ(d, m: 8)
    ..train(xb)
    ..add(xb);
  final r = pqIndex.search(xq, k);
  print(
    'IndexPQ recall@$k vs IndexFlat = '
    '${_recall(r, truth, k).toStringAsFixed(3)}',
  );
  print('');
  print('Try increasing m (must divide d) to trade memory for recall:');
  for (final mm in [4, 8, 16, 32]) {
    if (d % mm != 0) continue;
    final idx = IndexPQ(d, m: mm)
      ..train(xb)
      ..add(xb);
    final rec = _recall(idx.search(xq, k), truth, k);
    print(
      '  m=${mm.toString().padLeft(2)}: '
      '${mm * n} bytes, recall@$k = ${rec.toStringAsFixed(3)}',
    );
  }
}
