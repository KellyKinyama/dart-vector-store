/// Chapter 1 — Exact search with `IndexFlat`.
///
/// See `docs/01-flat-and-metrics.md`.
///
///  * PROBLEM: given a query, find its k closest DB vectors.
///  * SOLUTION: [IndexFlat] scans every DB vector and keeps the top-k.
///    Slow but 100% accurate — the ground truth for every other index.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dart_vector_store/dart_vector_store.dart';

Float32List _randomVectors({
  required int n,
  required int d,
  required int seed,
}) {
  final rng = math.Random(seed);
  final xs = Float32List(n * d);
  for (var i = 0; i < xs.length; i++) {
    xs[i] = rng.nextDouble() - 0.5;
  }
  return xs;
}

void main() {
  const d = 8;
  const n = 20;
  const k = 3;

  final xb = _randomVectors(n: n, d: d, seed: 42);
  final xq = Float32List.sublistView(xb, 5 * d, 6 * d); // query = row 5

  print('== PROBLEM ================================================');
  print('We have $n vectors of dimension $d and a single query.');
  print('We want the $k database vectors closest to it.');
  print('Without an index we would have to compare the query to ALL');
  print('$n vectors ourselves — that is exactly what IndexFlat does,');
  print('but wrapped in a nice API.');
  print('');

  print('== SOLUTION: IndexFlat with Metric.l2 ======================');
  final index = IndexFlat(d);
  index.add(xb);
  final r = index.search(xq, k);
  print('Query row 5 → top-$k neighbours');
  print('  labels:    ${r.labels}');
  print(
    '  distances: ${r.distances.map((v) => v.toStringAsFixed(4)).toList()}',
  );
  print('');
  print('Note the first result is id=5 with distance 0.0 — a vector');
  print('is its own nearest neighbour when it lives in the index.');
  print('');

  print('== Inner-product metric flips the ordering ================');
  final ip = IndexFlat(d, metric: Metric.innerProduct)..add(xb);
  final rIp = ip.search(xq, k);
  print('Same query with Metric.innerProduct:');
  print('  labels:    ${rIp.labels}');
  print(
    '  distances: ${rIp.distances.map((v) => v.toStringAsFixed(4)).toList()}',
  );
  print('L2 sorts small-to-big, IP sorts big-to-small. Same data,');
  print('different question.');
}
