/// Chapter 9 — Index factory strings + user ids via IDMap.
///
/// See `docs/09-factory-and-idmap.md`.
///
///  * PROBLEM 1: I don't want to import six different classes just to
///    A/B test index types.
///  * SOLUTION 1: [indexFactory] takes a compact description string
///    (mirroring FAISS's `index_factory`) and returns the concrete
///    Index.
///
///  * PROBLEM 2: The default id scheme is sequential — 0, 1, 2, ...
///    I have real primary keys.
///  * SOLUTION 2: Wrap any index in [IndexIDMap] and call
///    `addWithIds`. Searches return YOUR ids.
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

void main() {
  const d = 32;

  print('== PROBLEM 1 ===============================================');
  print('Compare six different indexes without importing six');
  print('different constructors.');
  print('');
  print('== SOLUTION 1: indexFactory ================================');
  final descriptions = [
    'Flat',
    'SQ8',
    'PQ8',
    'LSH64',
    'HNSW16',
    'IVF64,Flat',
    'IVF64,PQ8',
    'IDMap,Flat',
  ];
  for (final desc in descriptions) {
    final idx = indexFactory(d, desc);
    print(
      '  indexFactory(d=$d, "$desc")  →  '
      '${idx.runtimeType} (isTrained=${idx.isTrained})',
    );
  }
  print('');

  print('== PROBLEM 2 ===============================================');
  print('Auto-assigned 0..n-1 ids don\'t match my primary keys.');
  print('');
  print('== SOLUTION 2: wrap in IDMap ===============================');
  final xb = _clusters(n: 200, d: d, nClusters: 8, seed: 42);
  final ids = [for (var i = 0; i < 200; i++) 100000 + i * 7];
  final idx = IndexIDMap(indexFactory(d, 'Flat'));
  idx.addWithIds(xb, ids);

  final xq = Float32List.sublistView(xb, 10 * d, 11 * d);
  final r = idx.search(xq, 3);
  print('Query = row 10 in the DB (real id = ${ids[10]}).');
  print('Search returned:');
  for (var i = 0; i < r.k; i++) {
    final label = r.labels[i];
    final dist = r.distances[i];
    print('  #$i  id=$label  dist=${dist.toStringAsFixed(4)}');
  }
  print('');
  print('The first result MUST be id ${ids[10]}. If you had used a raw');
  print('IndexFlat, it would have said "10" — you would then have to');
  print('look up your ids yourself. IDMap does that for you.');
}
