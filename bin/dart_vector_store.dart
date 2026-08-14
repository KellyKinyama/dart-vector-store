/// Small end-to-end demo of the FAISS-in-Dart library:
///  1. Build a synthetic "clustered" dataset.
///  2. Build ground-truth nearest neighbours with [IndexFlat].
///  3. Search with an [IndexIVFPQ] built via the [indexFactory] and
///     report recall@10 vs ground truth.
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:dart_vector_store/dart_vector_store.dart';

Float32List _makeClusters({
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
      xs[i * d + j] = centers[c * d + j] + rng.nextDouble() - 0.5;
    }
  }
  return xs;
}

double _recall(SearchResult approx, SearchResult truth, int k) {
  var hits = 0;
  var total = 0;
  for (var q = 0; q < truth.nq; q++) {
    final gt = <int>{for (var i = 0; i < k; i++) truth.labels[q * truth.k + i]};
    for (var i = 0; i < k; i++) {
      final id = approx.labels[q * approx.k + i];
      if (id >= 0 && gt.contains(id)) hits++;
    }
    total += k;
  }
  return hits / total;
}

void main(List<String> args) {
  const d = 32;
  const n = 4000;
  const nq = 50;
  const k = 10;

  final xb = _makeClusters(n: n, d: d, nClusters: 20, seed: 42);
  final xq = _makeClusters(n: nq, d: d, nClusters: 20, seed: 7);

  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, k);
  print('Ground truth built with IndexFlat  (ntotal=${flat.ntotal})');

  final ivfpq = indexFactory(d, 'IVF64,PQ8') as IndexIVFPQ
    ..train(xb)
    ..add(xb)
    ..nprobe = 8;
  final approx = ivfpq.search(xq, k);
  print(
    'IVF64,PQ8 recall@$k = '
    '${_recall(approx, truth, k).toStringAsFixed(3)}',
  );

  final hnsw = IndexHNSWFlat(d, M: 32, efConstruction: 200, efSearch: 200)
    ..add(xb);
  print(
    'HNSW32       recall@$k = '
    '${_recall(hnsw.search(xq, k), truth, k).toStringAsFixed(3)}',
  );

  final lsh = IndexLSH(d, nbits: 64)..add(xb);
  print(
    'LSH64        recall@$k = '
    '${_recall(lsh.search(xq, k), truth, k).toStringAsFixed(3)}',
  );
}
