import 'dart:typed_data';

/// Distance metric supported by an [Index].
///
/// Mirrors FAISS's `faiss::MetricType`:
///  * [l2] — squared Euclidean distance, `sum_i (a_i - b_i)^2`. Smaller is
///    closer. This is the FAISS default.
///  * [innerProduct] — dot product `sum_i a_i * b_i`. **Larger** is closer.
///    For cosine similarity, normalize both database and query vectors
///    (see [l2Normalize]) and use [innerProduct].
enum Metric { l2, innerProduct }

/// Squared L2 distance between two dense vectors of dimension [d].
///
/// [a] and [b] must have length >= [aOffset]+d and [bOffset]+d.
double squaredL2(
  Float32List a,
  Float32List b,
  int d, {
  int aOffset = 0,
  int bOffset = 0,
}) {
  var s = 0.0;
  for (var i = 0; i < d; i++) {
    final diff = a[aOffset + i] - b[bOffset + i];
    s += diff * diff;
  }
  return s;
}

/// Inner product (dot) of two dense vectors of dimension [d].
double innerProduct(
  Float32List a,
  Float32List b,
  int d, {
  int aOffset = 0,
  int bOffset = 0,
}) {
  var s = 0.0;
  for (var i = 0; i < d; i++) {
    s += a[aOffset + i] * b[bOffset + i];
  }
  return s;
}

/// Returns the FAISS-convention distance for [metric]:
///   * [Metric.l2]           → squared L2  (smaller is better)
///   * [Metric.innerProduct] → dot product (larger is better)
double distance(
  Metric metric,
  Float32List a,
  Float32List b,
  int d, {
  int aOffset = 0,
  int bOffset = 0,
}) {
  return metric == Metric.l2
      ? squaredL2(a, b, d, aOffset: aOffset, bOffset: bOffset)
      : innerProduct(a, b, d, aOffset: aOffset, bOffset: bOffset);
}

/// True when smaller values of [metric] indicate a closer neighbour.
bool metricIsMinimizing(Metric metric) => metric == Metric.l2;
