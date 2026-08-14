import 'dart:typed_data';

import 'metric.dart';

/// The result of a k-NN search over `nq` query vectors.
///
/// Mirrors FAISS's `(D, I)` return: two flat `nq * k` matrices.
///  * [distances] — nq*k row-major matrix of distances (see [Metric] for
///    sort order).
///  * [labels] — nq*k row-major matrix of database ids. `-1` fills slots
///    when fewer than [k] neighbours were found (e.g. small IVF probe
///    covering < k vectors).
class SearchResult {
  SearchResult(this.nq, this.k, this.distances, this.labels);

  final int nq;
  final int k;
  final Float32List distances;
  final Int32List labels;

  /// Convenience row-slice; returns [k] `(label, distance)` pairs for query
  /// [q], skipping `-1` fillers.
  List<(int, double)> row(int q) {
    final out = <(int, double)>[];
    final base = q * k;
    for (var i = 0; i < k; i++) {
      final id = labels[base + i];
      if (id < 0) break;
      out.add((id, distances[base + i]));
    }
    return out;
  }
}

/// Result of a radius / range search — variable-length neighbour lists.
///
/// Layout mirrors FAISS's `RangeSearchResult`: [lims] is a length-`nq+1`
/// offset array so results for query `q` live at
/// `[lims[q] .. lims[q+1])` in [labels] and [distances].
class RangeSearchResult {
  RangeSearchResult(this.nq, this.lims, this.distances, this.labels);

  final int nq;
  final List<int> lims;
  final Float32List distances;
  final Int32List labels;

  int countFor(int q) => lims[q + 1] - lims[q];
}

/// Base class for every index. API mirrors FAISS's `faiss::Index`.
///
/// Vectors are always passed as row-major `Float32List` of length
/// `n * d`. Storing a raw flat buffer (instead of `List<List<double>>`)
/// keeps the layout compatible with FAISS and lets the search inner
/// loops iterate over `Float32List` slices directly.
abstract class Index {
  /// Vector dimensionality.
  int get d;

  /// Number of vectors currently in the index.
  int get ntotal;

  /// Distance metric used at search time.
  Metric get metric;

  /// Whether [train] has been called (if required). Flat-style indexes
  /// are trained by construction and return `true`.
  bool get isTrained;

  /// Fit any codebooks / centroids on training vectors. No-op for flat
  /// indexes; required before [add] for IVF/PQ/LSH/SQ variants.
  void train(Float32List xs);

  /// Append vectors to the index. `xs.length` must equal `n * d`.
  /// Assigned ids are `[ntotal, ntotal + n)`.
  void add(Float32List xs);

  /// Search the [k] nearest neighbours for each of the `nq` queries in
  /// [queries] (row-major nq × d).
  SearchResult search(Float32List queries, int k);

  /// Return every db vector within `radius` of each query. For
  /// [Metric.l2] radius is a *squared* threshold. For
  /// [Metric.innerProduct] the threshold is a lower bound on dot
  /// product (FAISS convention).
  RangeSearchResult rangeSearch(Float32List queries, double radius);

  /// Drop all stored vectors. Retains trained codebooks.
  void reset();

  /// Runtime consistency helper.
  void checkVectorLength(Float32List xs, {String what = 'vectors'}) {
    if (xs.length % d != 0) {
      throw ArgumentError(
        '$what length ${xs.length} is not a multiple of d=$d',
      );
    }
  }
}
