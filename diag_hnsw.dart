import 'dart:math' as math;
import 'dart:typed_data';
import 'package:dart_vector_store/dart_vector_store.dart';

Float32List clusters({
  required int n,
  required int d,
  required int k,
  required int seed,
}) {
  final rng = math.Random(seed);
  final centers = Float32List(k * d);
  for (var i = 0; i < centers.length; i++) {
    centers[i] = (rng.nextDouble() - 0.5) * 10;
  }
  final xs = Float32List(n * d);
  for (var i = 0; i < n; i++) {
    final c = rng.nextInt(k);
    for (var j = 0; j < d; j++) {
      xs[i * d + j] = centers[c * d + j] + (rng.nextDouble() - 0.5);
    }
  }
  return xs;
}

void main() {
  const d = 16;
  final xb = clusters(n: 1500, d: d, k: 12, seed: 42);
  final xq = clusters(n: 30, d: d, k: 12, seed: 7);

  final flat = IndexFlat(d)..add(xb);
  final truth = flat.search(xq, 5);

  for (final params in [
    (16, 40, 32),
    (16, 100, 100),
    (32, 100, 100),
    (32, 200, 200),
    (64, 200, 200),
  ]) {
    final hnsw = IndexHNSWFlat(
      d,
      M: params.$1,
      efConstruction: params.$2,
      efSearch: params.$3,
    )..add(xb);
    final r = hnsw.search(xq, 5);
    var hits = 0;
    for (var q = 0; q < 30; q++) {
      final gt = {for (var i = 0; i < 5; i++) truth.labels[q * 5 + i]};
      for (var i = 0; i < 5; i++) {
        if (r.labels[q * 5 + i] >= 0 && gt.contains(r.labels[q * 5 + i])) {
          hits++;
        }
      }
    }
    print(
      'M=${params.$1} efC=${params.$2} efS=${params.$3}: recall = '
      '${(hits / 150).toStringAsFixed(3)}',
    );
  }

  final hnsw = IndexHNSWFlat(d, M: 16, efConstruction: 40, efSearch: 64)
    ..add(xb);
  final q = Float32List.sublistView(xq, 0, d);
  final r = hnsw.search(q, 5);
  print('\nQuery 0:');
  print('  Truth  labels: ${List.generate(5, (i) => truth.labels[i])}');
  print(
    '  Truth  dists : '
    '${List.generate(5, (i) => truth.distances[i].toStringAsFixed(2))}',
  );
  print('  HNSW   labels: ${List.generate(5, (i) => r.labels[i])}');
  print(
    '  HNSW   dists : '
    '${List.generate(5, (i) => r.distances[i].toStringAsFixed(2))}',
  );
  print('\nVerify HNSW result distances:');
  for (var i = 0; i < 5; i++) {
    final id = r.labels[i];
    var s = 0.0;
    for (var j = 0; j < d; j++) {
      final diff = q[j] - xb[id * d + j];
      s += diff * diff;
    }
    print('  HNSW result $i: id=$id verified_sqL2=${s.toStringAsFixed(2)}');
  }
  print('Verify Truth distances:');
  for (var i = 0; i < 5; i++) {
    final id = truth.labels[i];
    var s = 0.0;
    for (var j = 0; j < d; j++) {
      final diff = q[j] - xb[id * d + j];
      s += diff * diff;
    }
    print('  Truth      $i: id=$id verified_sqL2=${s.toStringAsFixed(2)}');
  }
}
