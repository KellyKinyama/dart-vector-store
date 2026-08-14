/// Chapter 3 — IVF for speed.
///
/// See `docs/03-kmeans-and-ivf.md`.
///
///  * PROBLEM: brute-force search cost is O(nq * n * d). At n=20 000
///    this becomes noticeable per query.
///  * SOLUTION: partition the DB with k-means once (training), then at
///    query time only scan `nprobe` cells out of `nlist` — cutting the
///    per-query scan by roughly nprobe/nlist. [IndexIVFFlat] wraps
///    this up.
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
  const n = 20000;
  const nq = 100;
  const k = 10;

  final xb = _clusters(n: n, d: d, nClusters: 50, seed: 42);
  final xq = _clusters(n: nq, d: d, nClusters: 50, seed: 7);

  print('== PROBLEM =================================================');
  print('Database: n=$n vectors, dim=$d. Query batch: nq=$nq.');
  print('IndexFlat compares every query to every DB vector.');
  print('');

  final flat = IndexFlat(d)..add(xb);
  final swFlat = Stopwatch()..start();
  final truth = flat.search(xq, k);
  swFlat.stop();
  final flatMs = swFlat.elapsedMicroseconds / 1000.0;
  print(
    'IndexFlat: $nq queries in ${flatMs.toStringAsFixed(1)} ms  '
    '(baseline, 100% recall)',
  );
  print('');

  print('== SOLUTION: IndexIVFFlat with 200 cells ==================');
  final ivf = IndexIVFFlat(d, nlist: 200)
    ..train(xb)
    ..add(xb);

  print('nprobe |  time (ms) | recall@$k | vs Flat');
  print('-------+------------+-----------+---------');
  for (final np in [1, 4, 16, 64, 200]) {
    ivf.nprobe = np;
    final sw = Stopwatch()..start();
    final r = ivf.search(xq, k);
    sw.stop();
    final ms = sw.elapsedMicroseconds / 1000.0;
    final rec = _recall(r, truth, k);
    final speedup = flatMs / ms;
    print(
      '   ${np.toString().padLeft(3)} | '
      '${ms.toStringAsFixed(1).padLeft(10)} | '
      '${rec.toStringAsFixed(3).padLeft(9)} | '
      '${speedup.toStringAsFixed(1)}x',
    );
  }

  print('');
  print('Note: nprobe=200 (=nlist) scans everything, so recall=1.000');
  print('and the speedup is <1x — you paid for the partition without');
  print('using it. The sweet spot is usually somewhere around 8–64.');
}
