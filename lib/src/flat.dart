import 'dart:typed_data';

import 'index.dart';
import 'metric.dart';

/// Exact brute-force index — the FAISS `IndexFlatL2` / `IndexFlatIP`.
///
/// Every added vector is stored uncompressed in a single contiguous
/// `Float32List`. Search is a full scan: for each query we compute the
/// exact metric against every DB vector and keep the top-k. Slow at
/// scale (O(nq * ntotal * d)) but **exact** — this is the ground-truth
/// index that FAISS uses to measure recall of approximate indexes.
class IndexFlat extends Index {
  IndexFlat(this._d, {Metric metric = Metric.l2}) : _metric = metric;

  final int _d;
  final Metric _metric;
  Float32List _store = Float32List(0);
  int _n = 0;

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => _metric;
  @override
  bool get isTrained => true;

  /// Direct read-only view of vector [id] (length d).
  Float32List reconstruct(int id) {
    if (id < 0 || id >= _n) {
      throw RangeError.range(id, 0, _n - 1, 'id');
    }
    return Float32List.sublistView(_store, id * _d, (id + 1) * _d);
  }

  /// Flat backing store (`ntotal * d` floats, row-major).
  Float32List get raw => Float32List.sublistView(_store, 0, _n * _d);

  @override
  void train(Float32List xs) {
    /* nothing to train */
  }

  @override
  void add(Float32List xs) {
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final need = (_n + n) * _d;
    if (need > _store.length) {
      var cap = _store.length == 0 ? 16 * _d : _store.length;
      while (cap < need) {
        cap *= 2;
      }
      final grown = Float32List(cap);
      grown.setRange(0, _n * _d, _store);
      _store = grown;
    }
    _store.setRange(_n * _d, need, xs);
    _n += n;
  }

  @override
  SearchResult search(Float32List queries, int k) {
    checkVectorLength(queries, what: 'queries');
    if (k <= 0) throw ArgumentError.value(k, 'k', 'must be > 0');
    final nq = queries.length ~/ _d;
    final ks = k > _n ? _n : k;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    // Fill with sentinels (final layout on early-stopped rows).
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    final minimize = metricIsMinimizing(_metric);
    final worstInit = minimize ? double.infinity : -double.infinity;
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      // Top-k min-heap (for L2) or max-heap (for IP) as parallel arrays.
      // For small k a simple sorted insertion is fine and simpler than
      // a real heap; FAISS uses partial-sort for small k too.
      final topD = List<double>.filled(ks, worstInit);
      final topI = List<int>.filled(ks, -1);
      var worst = worstInit;
      for (var i = 0; i < _n; i++) {
        final di = distance(
          _metric,
          queries,
          _store,
          _d,
          aOffset: qOff,
          bOffset: i * _d,
        );
        if (minimize ? di < worst : di > worst) {
          _insertTopK(topD, topI, di, i, minimize);
          worst = topD[ks - 1];
        }
      }
      final base = q * k;
      for (var i = 0; i < ks; i++) {
        dists[base + i] = topD[i];
        labs[base + i] = topI[i];
      }
    }
    return SearchResult(nq, k, dists, labs);
  }

  @override
  RangeSearchResult rangeSearch(Float32List queries, double radius) {
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final lims = List<int>.filled(nq + 1, 0);
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final minimize = metricIsMinimizing(_metric);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      for (var i = 0; i < _n; i++) {
        final di = distance(
          _metric,
          queries,
          _store,
          _d,
          aOffset: qOff,
          bOffset: i * _d,
        );
        final keep = minimize ? di <= radius : di >= radius;
        if (keep) {
          labsBuf.add(i);
          distsBuf.add(di);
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
    _store = Float32List(0);
    _n = 0;
  }
}

/// Insert (v, idx) into a sorted parallel array of length k. Kept
/// public-in-file because [IndexIVFFlat] uses the same helper.
void _insertTopK(
  List<double> topD,
  List<int> topI,
  double v,
  int idx,
  bool minimize,
) {
  final k = topD.length;
  // find insertion position (smallest better than v for min-heap)
  var pos = k - 1;
  if (minimize) {
    if (v >= topD[pos]) return;
    while (pos > 0 && v < topD[pos - 1]) {
      topD[pos] = topD[pos - 1];
      topI[pos] = topI[pos - 1];
      pos--;
    }
  } else {
    if (v <= topD[pos]) return;
    while (pos > 0 && v > topD[pos - 1]) {
      topD[pos] = topD[pos - 1];
      topI[pos] = topI[pos - 1];
      pos--;
    }
  }
  topD[pos] = v;
  topI[pos] = idx;
}

/// Public re-export of the top-k insertion so other index files can
/// reuse it without duplicating code.
void insertTopK(
  List<double> topD,
  List<int> topI,
  double v,
  int idx,
  bool minimize,
) => _insertTopK(topD, topI, v, idx, minimize);

/// Wraps another index and lets callers use their own 64-bit ids.
///
/// FAISS `IndexIDMap` equivalent. Flat indexes don't natively support
/// `add_with_ids`; wrap them with [IndexIDMap] to attach arbitrary
/// integer ids that survive through [search].
class IndexIDMap extends Index {
  IndexIDMap(this.inner);

  final Index inner;
  final List<int> _ids = <int>[];

  @override
  int get d => inner.d;
  @override
  int get ntotal => inner.ntotal;
  @override
  Metric get metric => inner.metric;
  @override
  bool get isTrained => inner.isTrained;

  @override
  void train(Float32List xs) => inner.train(xs);

  @override
  void add(Float32List xs) => throw StateError(
    'IndexIDMap requires add_with_ids — use addWithIds() instead',
  );

  /// FAISS `add_with_ids`. `ids.length` must equal `xs.length ~/ d`.
  void addWithIds(Float32List xs, List<int> ids) {
    if (xs.length % d != 0) {
      throw ArgumentError('xs length not multiple of d');
    }
    final n = xs.length ~/ d;
    if (ids.length != n) {
      throw ArgumentError(
        'ids length ${ids.length} must equal number of vectors $n',
      );
    }
    inner.add(xs);
    _ids.addAll(ids);
  }

  @override
  SearchResult search(Float32List queries, int k) {
    final r = inner.search(queries, k);
    final relabeled = Int32List(r.labels.length);
    for (var i = 0; i < r.labels.length; i++) {
      final loc = r.labels[i];
      relabeled[i] = loc < 0 ? -1 : _ids[loc];
    }
    return SearchResult(r.nq, r.k, r.distances, relabeled);
  }

  @override
  RangeSearchResult rangeSearch(Float32List queries, double radius) {
    final r = inner.rangeSearch(queries, radius);
    final relabeled = Int32List(r.labels.length);
    for (var i = 0; i < r.labels.length; i++) {
      relabeled[i] = _ids[r.labels[i]];
    }
    return RangeSearchResult(r.nq, r.lims, r.distances, relabeled);
  }

  @override
  void reset() {
    inner.reset();
    _ids.clear();
  }
}
