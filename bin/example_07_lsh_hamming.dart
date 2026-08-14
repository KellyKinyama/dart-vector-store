/// Chapter 7 — LSH: sign-projection binary codes.
///
/// See `docs/07-lsh.md`.
///
///  * PROBLEM: even PQ codes are float-domain (via ADC). Some use
///    cases need the absolute cheapest possible per-pair comparison
///    — e.g. near-duplicate detection or a first-pass filter before
///    a re-ranker.
///  * SOLUTION: [IndexLSH] hashes each vector into a short bitstring
///    via random Gaussian hyperplanes. Compare with Hamming distance
///    (XOR + popcount) — arithmetic on 8 or 16 bytes.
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
  print(
    'Compare two $d-dim Float32 vectors: $d multiplies + $d adds. '
    'At n=$n, that becomes $n × ${d * 2} = ${n * d * 2} ops per query.',
  );
  print('For a "does this near-duplicate exist?" question that is');
  print('massive overkill — we only need approximate cluster identity.');
  print('');

  print('== SOLUTION: IndexLSH with sign-projection codes ==========');
  print('Recall@$k grows with more bits:');
  print('nbits | code bytes/vec | recall@$k');
  print('------+----------------+----------');
  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, k);
  for (final nbits in [32, 64, 128, 256, 512]) {
    final lsh = IndexLSH(d, nbits: nbits)..add(xb);
    final rec = _recall(lsh.search(xq, k), truth, k);
    print(
      '  ${nbits.toString().padLeft(3)} | '
      '${lsh.codeSize.toString().padLeft(14)} | '
      '${rec.toStringAsFixed(3).padLeft(9)}',
    );
  }
  print('');
  print('Two things to notice:');
  print(' 1. Storage stays TINY compared with the ${d * 4}-byte raw vector.');
  print(' 2. Recall improves with more bits — but plateaus, because');
  print('    LSH resolves cluster identity, not fine within-cluster');
  print('    order. That is why real systems use LSH as a first-pass');
  print('    filter and re-rank the surviving candidates.');
}
