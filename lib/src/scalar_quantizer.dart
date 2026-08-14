import 'dart:typed_data';

import 'index.dart';
import 'metric.dart';

/// 8-bit scalar quantizer — the FAISS `IndexScalarQuantizer` with
/// `QT_8bit`.
///
/// Per-dimension min/max are learned at train time; each component is
/// then linearly mapped into `[0..255]`. Storage is `d` bytes per
/// vector — quarter the size of float32 — with a small precision hit
/// (usually within 1-2% recall on natural embeddings).
///
/// Search decompresses each candidate on the fly and runs an exact
/// squared-L2 comparison.
class IndexScalarQuantizer extends Index {
  IndexScalarQuantizer(this._d);

  final int _d;
  Float32List _vmin = Float32List(0);
  Float32List _vdiff = Float32List(0);
  Uint8List _codes = Uint8List(0);
  int _n = 0;
  bool _trained = false;

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => Metric.l2;
  @override
  bool get isTrained => _trained;

  @override
  void train(Float32List xs) {
    checkVectorLength(xs, what: 'train xs');
    final n = xs.length ~/ _d;
    if (n < 1) throw ArgumentError('need at least one training vector');
    _vmin = Float32List(_d);
    final vmax = Float32List(_d);
    for (var j = 0; j < _d; j++) {
      _vmin[j] = double.infinity;
      vmax[j] = -double.infinity;
    }
    for (var i = 0; i < n; i++) {
      final base = i * _d;
      for (var j = 0; j < _d; j++) {
        final v = xs[base + j];
        if (v < _vmin[j]) _vmin[j] = v;
        if (v > vmax[j]) vmax[j] = v;
      }
    }
    _vdiff = Float32List(_d);
    for (var j = 0; j < _d; j++) {
      final diff = vmax[j] - _vmin[j];
      _vdiff[j] = diff <= 0 ? 1.0 : diff;
    }
    _trained = true;
  }

  @override
  void add(Float32List xs) {
    if (!_trained) throw StateError('SQ.add: train first');
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final need = (_n + n) * _d;
    if (need > _codes.length) {
      var cap = _codes.length == 0 ? 16 * _d : _codes.length;
      while (cap < need) {
        cap *= 2;
      }
      final grown = Uint8List(cap);
      grown.setRange(0, _n * _d, _codes);
      _codes = grown;
    }
    for (var i = 0; i < n; i++) {
      final vBase = i * _d;
      final cBase = (_n + i) * _d;
      for (var j = 0; j < _d; j++) {
        final norm = (xs[vBase + j] - _vmin[j]) / _vdiff[j];
        final clamped = norm.clamp(0.0, 1.0);
        _codes[cBase + j] = (clamped * 255.0 + 0.5).toInt();
      }
    }
    _n += n;
  }

  double _sqL2Decoded(Float32List q, int qOff, int id) {
    final base = id * _d;
    var s = 0.0;
    for (var j = 0; j < _d; j++) {
      final rec = _vmin[j] + (_codes[base + j] / 255.0) * _vdiff[j];
      final diff = q[qOff + j] - rec;
      s += diff * diff;
    }
    return s;
  }

  @override
  SearchResult search(Float32List queries, int k) {
    if (!_trained) throw StateError('SQ.search: train first');
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      final topD = List<double>.filled(k, double.infinity);
      final topI = List<int>.filled(k, -1);
      for (var i = 0; i < _n; i++) {
        final di = _sqL2Decoded(queries, qOff, i);
        if (di < topD[k - 1]) {
          var pos = k - 1;
          while (pos > 0 && di < topD[pos - 1]) {
            topD[pos] = topD[pos - 1];
            topI[pos] = topI[pos - 1];
            pos--;
          }
          topD[pos] = di;
          topI[pos] = i;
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
    if (!_trained) throw StateError('SQ.rangeSearch: train first');
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      for (var i = 0; i < _n; i++) {
        final di = _sqL2Decoded(queries, qOff, i);
        if (di <= radius) {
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
    _codes = Uint8List(0);
    _n = 0;
  }
}
