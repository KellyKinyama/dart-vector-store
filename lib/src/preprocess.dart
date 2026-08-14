import 'dart:math' as math;
import 'dart:typed_data';

/// Row-wise L2-normalize every d-dim vector in [xs] **in place**.
///
/// FAISS pattern for cosine similarity: normalize both database and
/// queries, then use [Metric.innerProduct].
void l2Normalize(Float32List xs, int d) {
  final n = xs.length ~/ d;
  for (var i = 0; i < n; i++) {
    final base = i * d;
    var s = 0.0;
    for (var j = 0; j < d; j++) {
      final v = xs[base + j];
      s += v * v;
    }
    if (s <= 0) continue;
    final inv = 1.0 / math.sqrt(s);
    for (var j = 0; j < d; j++) {
      xs[base + j] = xs[base + j] * inv;
    }
  }
}

/// Non-mutating variant of [l2Normalize].
Float32List l2Normalized(Float32List xs, int d) {
  final out = Float32List.fromList(xs);
  l2Normalize(out, d);
  return out;
}
