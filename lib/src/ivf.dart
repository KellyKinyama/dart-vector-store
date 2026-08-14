import 'dart:typed_data';

import 'flat.dart';
import 'index.dart';
import 'kmeans.dart';
import 'metric.dart';

/// Cell-probe (inverted-file) index — the FAISS `IndexIVFFlat`.
///
/// Training partitions the space into [nlist] Voronoi cells via
/// k-means. `add` assigns each vector to its nearest centroid and
/// stores it in that cell's inverted list. `search` picks the
/// [nprobe] nearest centroids for each query and only scans those
/// inverted lists — trading a small recall drop for a large speedup.
///
///  * As a rule of thumb (from the FAISS wiki), `nlist ~ C * sqrt(n)`
///    with `C ≈ 10`.
///  * Increasing [nprobe] recovers recall at the cost of scan time.
///    `nprobe = nlist` degenerates to an [IndexFlat] scan.
class IndexIVFFlat extends Index {
  IndexIVFFlat(
    this._d, {
    required this.nlist,
    Metric metric = Metric.l2,
    this.nprobe = 1,
    int seed = 1234,
    int niter = 25,
  }) : _metric = metric,
       _quantizer = Kmeans(d: _d, k: nlist, niter: niter, seed: seed);

  final int _d;
  final Metric _metric;
  final int nlist;
  int nprobe;

  final Kmeans _quantizer;
  bool _trained = false;
  int _n = 0;

  /// Inverted lists: for each cell, the concatenated vectors and their
  /// original database ids.
  late final List<Float32List> _invVecs = List<Float32List>.generate(
    nlist,
    (_) => Float32List(0),
  );
  late final List<int> _invCounts = List<int>.filled(nlist, 0);
  late final List<Int32List> _invIds = List<Int32List>.generate(
    nlist,
    (_) => Int32List(0),
  );

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => _metric;
  @override
  bool get isTrained => _trained;

  Float32List get centroids => _quantizer.centroids;

  @override
  void train(Float32List xs) {
    checkVectorLength(xs, what: 'train xs');
    _quantizer.train(xs);
    _trained = true;
  }

  @override
  void add(Float32List xs) {
    if (!_trained) {
      throw StateError('IndexIVFFlat.add: call train() first');
    }
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    for (var i = 0; i < n; i++) {
      final cell = _quantizer.assign(xs, offset: i * _d);
      _pushToCell(cell, xs, i * _d, _n + i);
    }
    _n += n;
  }

  void _pushToCell(int cell, Float32List xs, int offset, int id) {
    final count = _invCounts[cell];
    // Grow buffers geometrically.
    if ((count + 1) * _d > _invVecs[cell].length) {
      final cap = _invVecs[cell].length == 0
          ? 4 * _d
          : _invVecs[cell].length * 2;
      final grownV = Float32List(cap);
      grownV.setRange(0, count * _d, _invVecs[cell]);
      _invVecs[cell] = grownV;
      final grownI = Int32List(cap ~/ _d);
      grownI.setRange(0, count, _invIds[cell]);
      _invIds[cell] = grownI;
    }
    _invVecs[cell].setRange(count * _d, (count + 1) * _d, xs, offset);
    _invIds[cell][count] = id;
    _invCounts[cell] = count + 1;
  }

  /// Return the [nprobe] closest centroids for the query at
  /// `queries[qOff..qOff+d]`, sorted best-first.
  List<int> _probeCells(Float32List queries, int qOff) {
    final probes = nprobe.clamp(1, nlist);
    final topD = List<double>.filled(probes, double.infinity);
    final topI = List<int>.filled(probes, -1);
    for (var c = 0; c < nlist; c++) {
      final di = squaredL2(
        queries,
        _quantizer.centroids,
        _d,
        aOffset: qOff,
        bOffset: c * _d,
      );
      insertTopK(topD, topI, di, c, true);
    }
    return topI.where((i) => i >= 0).toList();
  }

  @override
  SearchResult search(Float32List queries, int k) {
    if (!_trained) {
      throw StateError('IndexIVFFlat.search: call train() first');
    }
    checkVectorLength(queries, what: 'queries');
    if (k <= 0) throw ArgumentError.value(k, 'k', 'must be > 0');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    final minimize = metricIsMinimizing(_metric);
    final worstInit = minimize ? double.infinity : -double.infinity;
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      final cells = _probeCells(queries, qOff);
      final topD = List<double>.filled(k, worstInit);
      final topI = List<int>.filled(k, -1);
      for (final cell in cells) {
        final vecs = _invVecs[cell];
        final ids = _invIds[cell];
        final count = _invCounts[cell];
        for (var i = 0; i < count; i++) {
          final di = distance(
            _metric,
            queries,
            vecs,
            _d,
            aOffset: qOff,
            bOffset: i * _d,
          );
          insertTopK(topD, topI, di, ids[i], minimize);
        }
      }
      final base = q * k;
      for (var i = 0; i < k; i++) {
        dists[base + i] = topD[i];
        labs[base + i] = topI[i];
      }
    }
    return SearchResult(nq, k, dists, labs);
  }

  @override
  RangeSearchResult rangeSearch(Float32List queries, double radius) {
    if (!_trained) {
      throw StateError('IndexIVFFlat.rangeSearch: call train() first');
    }
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final minimize = metricIsMinimizing(_metric);
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      for (final cell in _probeCells(queries, qOff)) {
        final vecs = _invVecs[cell];
        final ids = _invIds[cell];
        final count = _invCounts[cell];
        for (var i = 0; i < count; i++) {
          final di = distance(
            _metric,
            queries,
            vecs,
            _d,
            aOffset: qOff,
            bOffset: i * _d,
          );
          final keep = minimize ? di <= radius : di >= radius;
          if (keep) {
            labsBuf.add(ids[i]);
            distsBuf.add(di);
          }
        }
      }
      lims[q + 1] = labsBuf.length;
    }
    return RangeSearchResult(
      nq,
      lims,
      Float32List.fromList(distsBuf),
      Int32List.fromList(labsBuf),
    );
  }

  @override
  void reset() {
    for (var c = 0; c < nlist; c++) {
      _invVecs[c] = Float32List(0);
      _invIds[c] = Int32List(0);
      _invCounts[c] = 0;
    }
    _n = 0;
  }
}
