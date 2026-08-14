/// Chapter 2 — Cosine similarity via L2 normalization.
///
/// See `docs/02-cosine-similarity.md`.
///
///  * PROBLEM: cosine similarity is what most embedding models are
///    trained for, but FAISS only ships L2 and inner-product metrics.
///  * SOLUTION: L2-normalize both database AND queries, then use
///    [Metric.innerProduct] — the dot product OF unit vectors equals
///    the cosine of the angle between them.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dart_vector_store/dart_vector_store.dart';

Float32List _vec(List<double> values) => Float32List.fromList(values);

void main() {
  const d = 4;

  // Three "documents". Vectors 0 and 1 point in almost the same
  // direction — should be judged similar under cosine. Vector 2 is a
  // scaled-up copy of vector 0 — cosine says "identical direction"
  // but L2 says "far away".
  final xb = _vec([
    1.0, 0.0, 0.0, 0.0, // id 0: unit along x
    0.99, 0.14, 0.0, 0.0, // id 1: tiny angle to id 0
    5.0, 0.0, 0.0, 0.0, // id 2: same direction as id 0, 5x length
  ]);
  final xq = _vec([1.0, 0.0, 0.0, 0.0]);

  print('== PROBLEM =================================================');
  print("Users expect vectors 0, 1, 2 to all be judged 'similar' to");
  print("the query — they all point along +x. Let's see what raw L2");
  print('and raw inner product say when we ignore normalization.');
  print('');

  final flatL2 = IndexFlat(d)..add(xb);
  final rL2 = flatL2.search(xq, 3);
  print('Raw L2 (Metric.l2):');
  print('  labels:    ${rL2.labels}');
  print(
    '  distances: ${rL2.distances.map((v) => v.toStringAsFixed(3)).toList()}',
  );
  print('  → id 2 looks FAR away because its magnitude is 5.');
  print('');

  final flatIpRaw = IndexFlat(d, metric: Metric.innerProduct)..add(xb);
  final rIp = flatIpRaw.search(xq, 3);
  print('Raw inner product (Metric.innerProduct, NO normalization):');
  print('  labels:    ${rIp.labels}');
  print(
    '  distances: ${rIp.distances.map((v) => v.toStringAsFixed(3)).toList()}',
  );
  print('  → id 2 wins because it is longer, not because it is closer');
  print('    in angle. That is not cosine similarity.');
  print('');

  print('== SOLUTION: normalize database AND query ==================');
  final xbNorm = l2Normalized(xb, d);
  final xqNorm = l2Normalized(xq, d);
  final cosine = IndexFlat(d, metric: Metric.innerProduct)..add(xbNorm);
  final rC = cosine.search(xqNorm, 3);
  print('Now distances ARE cosine similarities in [-1, 1]:');
  print('  labels:    ${rC.labels}');
  print(
    '  distances: ${rC.distances.map((v) => v.toStringAsFixed(3)).toList()}',
  );
  final t0 = rC.distances[0];
  final t1 = rC.distances[1];
  final t2 = rC.distances[2];
  print(
    '  id 0 cos ≈ ${t0.toStringAsFixed(3)}, '
    'id 2 cos ≈ ${t1.toStringAsFixed(3)} (same direction!), '
    'id 1 cos ≈ ${t2.toStringAsFixed(3)}',
  );
  print('  → magnitude no longer confuses the ranking.');
  print('');

  // Sanity check: on unit vectors, ||a-b||^2 = 2 - 2 cos(a,b), so L2
  // and cosine agree on ordering.
  final flatL2Norm = IndexFlat(d)..add(xbNorm);
  final rL2Norm = flatL2Norm.search(xqNorm, 3);
  print('For comparison, L2 on normalized vectors:');
  print('  labels: ${rL2Norm.labels}');
  print('  → same order — because on the unit sphere,');
  print(
    '    ||a-b||² = 2 - 2 cos(a,b), so smaller L2 ⇔ larger cos. '
    'Both metrics give the same ranking; the DISTANCES differ.',
  );

  // Round-trip: for unit vectors, cos = 1 - 0.5 * L2^2.
  final derived = 1 - 0.5 * rL2Norm.distances[1];
  print(
    '    Derived cosine from L2² of second result = '
    '${derived.toStringAsFixed(3)} (matches ${t1.toStringAsFixed(3)}). '
    'Bonus math checks out. ${(derived - t1).abs() < 1e-4 ? '✓' : '✗'}',
  );
}
