import 'dart:math' as math;
import 'dart:typed_data';

import 'metric.dart';

/// Lloyd-algorithm k-means with k-means++ initialization.
///
/// Used internally by FAISS-style approximate indexes:
///  * [IndexIVFFlat] — coarse quantizer centroids
///  * [ProductQuantizer] — one k-means per subspace
///  * [IndexIVFPQ] — both of the above
///
/// The API stays deliberately small: fit, then read [centroids] as a
/// row-major `Float32List` of length `k * d`.
class Kmeans {
  Kmeans({
    required this.d,
    required this.k,
    this.niter = 25,
    this.minPointsPerCentroid = 1,
    this.seed = 1234,
    this.metric = Metric.l2,
  });

  final int d;
  final int k;
  final int niter;
  final int minPointsPerCentroid;
  final int seed;
  final Metric metric;

  late Float32List centroids;

  /// Fit centroids on training vectors [xs] (row-major `n * d`).
  ///
  /// Returns the mean squared distance to the assigned centroid on
  /// the last iteration (analogue of FAISS `Clustering::obj`).
  double train(Float32List xs) {
    if (xs.length % d != 0) {
      throw ArgumentError('xs length ${xs.length} not multiple of d=$d');
    }
    final n = xs.length ~/ d;
    if (n < k) {
      throw ArgumentError('need at least k=$k training points, got $n');
    }
    final rng = math.Random(seed);
    centroids = _kmeansPlusPlusInit(xs, n, rng);
    var lastObj = 0.0;
    final counts = Int32List(k);
    final nextCentroids = Float32List(k * d);
    for (var it = 0; it < niter; it++) {
      // Reset accumulators.
      for (var i = 0; i < k; i++) {
        counts[i] = 0;
      }
      for (var i = 0; i < nextCentroids.length; i++) {
        nextCentroids[i] = 0.0;
      }
      var obj = 0.0;
      for (var i = 0; i < n; i++) {
        final off = i * d;
        var best = 0;
        var bestD = double.infinity;
        for (var c = 0; c < k; c++) {
          final di = squaredL2(xs, centroids, d, aOffset: off, bOffset: c * d);
          if (di < bestD) {
            bestD = di;
            best = c;
          }
        }
        obj += bestD;
        counts[best]++;
        final tgt = best * d;
        for (var j = 0; j < d; j++) {
          nextCentroids[tgt + j] += xs[off + j];
        }
      }
      // Divide, and handle empty clusters by stealing from the fattest.
      for (var c = 0; c < k; c++) {
        if (counts[c] >= minPointsPerCentroid) {
          final inv = 1.0 / counts[c];
          final tgt = c * d;
          for (var j = 0; j < d; j++) {
            centroids[tgt + j] = nextCentroids[tgt + j] * inv;
          }
        } else {
          // Steal: pick a point from the largest cluster with a tiny
          // random perturbation, matching FAISS's `split_clusters`.
          var big = 0;
          for (var cc = 1; cc < k; cc++) {
            if (counts[cc] > counts[big]) big = cc;
          }
          final srcBase = big * d;
          final dstBase = c * d;
          for (var j = 0; j < d; j++) {
            final jitter = (rng.nextDouble() - 0.5) * 1e-6;
            centroids[dstBase + j] = centroids[srcBase + j] + jitter;
          }
          counts[c] = counts[big] ~/ 2;
          counts[big] -= counts[c];
        }
      }
      lastObj = obj / n;
    }
    return lastObj;
  }

  Float32List _kmeansPlusPlusInit(Float32List xs, int n, math.Random rng) {
    final out = Float32List(k * d);
    final first = rng.nextInt(n);
    out.setRange(0, d, xs.sublist(first * d, (first + 1) * d));
    final closest = Float32List(n);
    for (var i = 0; i < n; i++) {
      closest[i] = squaredL2(xs, out, d, aOffset: i * d, bOffset: 0);
    }
    for (var c = 1; c < k; c++) {
      var sum = 0.0;
      for (var i = 0; i < n; i++) {
        sum += closest[i];
      }
      if (sum <= 0) {
        // Degenerate — all points identical. Pick randomly.
        final r = rng.nextInt(n);
        out.setRange(c * d, (c + 1) * d, xs.sublist(r * d, (r + 1) * d));
      } else {
        var target = rng.nextDouble() * sum;
        var pick = n - 1;
        for (var i = 0; i < n; i++) {
          target -= closest[i];
          if (target <= 0) {
            pick = i;
            break;
          }
        }
        out.setRange(c * d, (c + 1) * d, xs.sublist(pick * d, (pick + 1) * d));
      }
      // Update running min-distance to any chosen centroid.
      for (var i = 0; i < n; i++) {
        final di = squaredL2(xs, out, d, aOffset: i * d, bOffset: c * d);
        if (di < closest[i]) closest[i] = di;
      }
    }
    return out;
  }

  /// Nearest centroid index (0..k-1) for a single vector at [xs] +
  /// [offset]. Useful for encoding new vectors after training.
  int assign(Float32List xs, {int offset = 0}) {
    var best = 0;
    var bestD = double.infinity;
    for (var c = 0; c < k; c++) {
      final di = squaredL2(xs, centroids, d, aOffset: offset, bOffset: c * d);
      if (di < bestD) {
        bestD = di;
        best = c;
      }
    }
    return best;
  }
}
