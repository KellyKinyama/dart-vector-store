/// Chapter 8 — HNSW: graph-based navigation.
///
/// See `docs/08-hnsw.md`.
///
///  * PROBLEM: IVF's hard cell boundaries make it hard to reach very
///    high recall (95%+) without probing many cells.
///  * SOLUTION: [IndexHNSWFlat] builds a hierarchical navigable
///    small-world graph. Search starts at an entry point and greedily
///    walks toward the query — typically ≤ log(n) distance computes
///    per query at 95%+ recall.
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
  const d = 16;
  const n = 2000;
  const nq = 100;
  const k = 10;

  final xb = _clusters(n: n, d: d, nClusters: 15, seed: 42);
  final xq = _clusters(n: nq, d: d, nClusters: 15, seed: 7);

  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, k);

  print('== PROBLEM =================================================');
  print('We want > 95% recall@$k, but we don\'t want to probe every');
  print('cell in an IVF (defeats the point) or pay for HNSW\'s memory');
  print('for no reason. What params should we pick?');
  print('');

  print('== SOLUTION: HNSW — sweep the (M, efC, efS) triangle ======');
  print('   M | efConstruction | efSearch | build (ms) | search (ms) | recall');
  print('-----+----------------+----------+------------+-------------+-------');
  final points = [
    (M: 16, efC: 40, efS: 16),
    (M: 16, efC: 40, efS: 64),
    (M: 32, efC: 100, efS: 64),
    (M: 32, efC: 200, efS: 128),
    (M: 32, efC: 200, efS: 200),
  ];
  for (final p in points) {
    final swBuild = Stopwatch()..start();
    final hnsw = IndexHNSWFlat(
      d,
      M: p.M,
      efConstruction: p.efC,
      efSearch: p.efS,
    )..add(xb);
    swBuild.stop();

    final swSearch = Stopwatch()..start();
    final r = hnsw.search(xq, k);
    swSearch.stop();

    final rec = _recall(r, truth, k);
    print(
      '  ${p.M.toString().padLeft(2)} | '
      '${p.efC.toString().padLeft(14)} | '
      '${p.efS.toString().padLeft(8)} | '
      '${(swBuild.elapsedMicroseconds / 1000).toStringAsFixed(1).padLeft(10)} | '
      '${(swSearch.elapsedMicroseconds / 1000).toStringAsFixed(1).padLeft(11)} | '
      '${rec.toStringAsFixed(3)}',
    );
  }

  print('');
  print('Takeaway: efSearch is your query-time knob — you can tune it');
  print('per request. M and efConstruction are baked in at build time.');
  print('For a "high recall no matter what" answer, M=32, efC=200,');
  print('efS=200 is a good starting point; then dial efS down for');
  print('lower-latency queries and up for higher-recall ones.');
}
