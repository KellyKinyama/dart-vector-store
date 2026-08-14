/// Chapter 6 — SQ8: quick 4× memory savings.
///
/// See `docs/06-scalar-quantization.md`.
///
///  * PROBLEM: PQ is powerful but has knobs to tune. Sometimes you
///    just want the simplest possible 4× compression that works.
///  * SOLUTION: [IndexScalarQuantizer] learns per-dimension min/max
///    at training and stores each component as one byte.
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
  const d = 32;
  const n = 5000;
  const nq = 200;
  const k = 10;

  final xb = _clusters(n: n, d: d, nClusters: 20, seed: 42);
  final xq = _clusters(n: nq, d: d, nClusters: 20, seed: 7);

  print('== PROBLEM =================================================');
  final rawBytes = n * d * 4;
  print(
    'Raw Float32 storage: $rawBytes bytes '
    '(${(rawBytes / 1024).toStringAsFixed(1)} KB).',
  );
  print('');

  print('== SOLUTION: IndexScalarQuantizer (SQ8) ====================');
  final sq = IndexScalarQuantizer(d)
    ..train(xb)
    ..add(xb);
  final sqBytes = n * d;
  print(
    'SQ8 storage: $sqBytes bytes '
    '(${(sqBytes / 1024).toStringAsFixed(1)} KB, exactly 4× smaller).',
  );
  print('');

  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, k);
  final r = sq.search(xq, k);
  final rec = _recall(r, truth, k);
  print('Recall@$k vs exact IndexFlat = ${rec.toStringAsFixed(3)}');
  print('');
  print('SQ8 is often the right first thing to try when memory is');
  print('tight and you don\'t want to think about codebook sizes.');
}
