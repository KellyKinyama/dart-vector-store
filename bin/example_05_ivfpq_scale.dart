/// Chapter 5 — IVF + PQ (IVFADC), the FAISS workhorse.
///
/// See `docs/05-ivfpq-scale.md`.
///
///  * PROBLEM: Flat is exact but slow. IVF is fast but stores full
///    floats. PQ is compressed but scans every code.
///  * SOLUTION: [IndexIVFPQ] does both. Coarse quantizer partitions
///    the space into cells; each vector is stored as a PQ code of its
///    residual to its cell centroid. At query time we probe `nprobe`
///    cells and do ADC over their compressed codes.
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
  const n = 20000;
  const nq = 200;
  const k = 10;

  final xb = _clusters(n: n, d: d, nClusters: 40, seed: 42);
  final xq = _clusters(n: nq, d: d, nClusters: 40, seed: 7);

  print('== PROBLEM =================================================');
  final rawKb = n * d * 4 / 1024;
  print('Dataset: n=$n, d=$d.');
  print('Flat storage would be ${rawKb.toStringAsFixed(0)} KB.');
  print('');

  final flat = IndexFlat(d)..add(xb);
  final swFlat = Stopwatch()..start();
  final truth = flat.search(xq, k);
  swFlat.stop();
  final flatMs = swFlat.elapsedMicroseconds / 1000.0;
  print(
    'IndexFlat baseline: $nq queries in '
    '${flatMs.toStringAsFixed(1)} ms, 100% recall.',
  );
  print('');

  print('== SOLUTION: IndexIVFPQ (IVFADC) ===========================');
  print('Building IVF100,PQ8 — 100 cells, 8 bytes/vector...');
  final ivfpq = indexFactory(d, 'IVF100,PQ8') as IndexIVFPQ;
  ivfpq
    ..train(xb)
    ..add(xb);
  final pqKb = n * 8 / 1024;
  print(
    'Compressed storage: ${pqKb.toStringAsFixed(0)} KB '
    '(${(rawKb / pqKb).toStringAsFixed(1)}× smaller).',
  );
  print('');

  print('nprobe |  time (ms) | recall@$k | vs Flat');
  print('-------+------------+-----------+---------');
  for (final np in [1, 4, 16, 32, 100]) {
    ivfpq.nprobe = np;
    final sw = Stopwatch()..start();
    final r = ivfpq.search(xq, k);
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
  print('Two things to notice:');
  print(' 1. MEMORY: 32× smaller storage — the headline win.');
  print(' 2. TIME:   at only $n vectors the per-cell LUT build cost');
  print('    dominates. IVFADC needs a big database (millions of');
  print('    vectors per cell) before its search time also beats');
  print('    Flat. That is fundamental — it is why the FAISS wiki');
  print('    recommends IVFPQ for datasets of ≥ 1 million vectors.');
  print('');
  print('The recall plateau you see is another honest limitation:');
  print('with only 256 codewords per PQ subspace, tightly-packed');
  print('clusters lose fine-grained ordering. Bump m (or use SQ8');
  print('instead) if you need higher recall — see example_04 / _06.');
}
