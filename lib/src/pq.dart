import 'dart:typed_data';

import 'flat.dart';
import 'index.dart';
import 'kmeans.dart';
import 'metric.dart';

/// Product Quantizer — the compression core of FAISS's PQ family.
///
/// A d-dim vector is split into [m] contiguous sub-vectors of size
/// `dsub = d / m`. Each sub-space has its own codebook of `2^nbits`
/// centroids trained by k-means. The vector is encoded as [m] byte
/// codes (nbits fixed at 8 here — the common FAISS default and the
/// only value where each subcode maps to exactly one byte).
///
/// This class is a codec: it doesn't do search. See [IndexPQ] and
/// `IndexIVFPQ`.
class ProductQuantizer {
  ProductQuantizer({
    required this.d,
    required this.m,
    this.nbits = 8,
    this.seed = 1234,
    this.niter = 25,
  }) : dsub = d ~/ m,
       ksub = 1 << nbits {
    if (d % m != 0) {
      throw ArgumentError('d=$d must be a multiple of m=$m');
    }
    if (nbits != 8) {
      throw ArgumentError('only nbits=8 is supported');
    }
  }

  final int d;
  final int m;
  final int nbits;
  final int dsub;
  final int ksub;
  final int seed;
  final int niter;

  /// Row-major `m * ksub * dsub` centroid table. `centroids(sub, code)`
  /// starts at `sub * ksub * dsub + code * dsub`.
  late Float32List centroids;
  bool _trained = false;
  bool get isTrained => _trained;

  int _subOffset(int sub) => sub * ksub * dsub;

  /// Fit sub-codebooks. Passing more training points per centroid
  /// yields more stable codebooks; FAISS recommends >= 40 * ksub.
  void train(Float32List xs) {
    if (xs.length % d != 0) {
      throw ArgumentError('train xs length not multiple of d');
    }
    final n = xs.length ~/ d;
    centroids = Float32List(m * ksub * dsub);
    // Slice one subspace at a time to avoid m*n*d intermediate.
    final subBuf = Float32List(n * dsub);
    for (var sub = 0; sub < m; sub++) {
      for (var i = 0; i < n; i++) {
        subBuf.setRange(i * dsub, (i + 1) * dsub, xs, i * d + sub * dsub);
      }
      final km = Kmeans(d: dsub, k: ksub, niter: niter, seed: seed + sub);
      km.train(subBuf);
      centroids.setRange(
        _subOffset(sub),
        _subOffset(sub) + ksub * dsub,
        km.centroids,
      );
    }
    _trained = true;
  }

  /// Encode `n` vectors to [m] bytes each. Returns a `Uint8List` of
  /// length `n * m`.
  Uint8List encode(Float32List xs) {
    if (!_trained) throw StateError('PQ not trained');
    if (xs.length % d != 0) {
      throw ArgumentError('xs length not multiple of d');
    }
    final n = xs.length ~/ d;
    final out = Uint8List(n * m);
    for (var i = 0; i < n; i++) {
      for (var sub = 0; sub < m; sub++) {
        final subOff = _subOffset(sub);
        final vecOff = i * d + sub * dsub;
        var best = 0;
        var bestD = double.infinity;
        for (var c = 0; c < ksub; c++) {
          var s = 0.0;
          final cOff = subOff + c * dsub;
          for (var j = 0; j < dsub; j++) {
            final diff = xs[vecOff + j] - centroids[cOff + j];
            s += diff * diff;
          }
          if (s < bestD) {
            bestD = s;
            best = c;
          }
        }
        out[i * m + sub] = best;
      }
    }
    return out;
  }

  /// Decode `n` PQ-coded vectors back into their (lossy) `Float32List`
  /// reconstructions.
  Float32List decode(Uint8List codes) {
    if (!_trained) throw StateError('PQ not trained');
    if (codes.length % m != 0) {
      throw ArgumentError('codes length not multiple of m');
    }
    final n = codes.length ~/ m;
    final out = Float32List(n * d);
    for (var i = 0; i < n; i++) {
      for (var sub = 0; sub < m; sub++) {
        final subOff = _subOffset(sub);
        final code = codes[i * m + sub];
        final srcOff = subOff + code * dsub;
        final dstOff = i * d + sub * dsub;
        for (var j = 0; j < dsub; j++) {
          out[dstOff + j] = centroids[srcOff + j];
        }
      }
    }
    return out;
  }

  /// Precompute the Asymmetric Distance Computation lookup table for
  /// a query at `q[qOff..qOff+d]`. Result is `m * ksub` floats where
  /// entry `(sub, c)` is `||q_sub - centroid(sub,c)||^2`.
  ///
  /// Distance to a coded vector = sum over `sub` of `lut[sub, code[sub]]`.
  Float32List buildDistanceTable(Float32List q, {int qOff = 0}) {
    if (!_trained) throw StateError('PQ not trained');
    final lut = Float32List(m * ksub);
    for (var sub = 0; sub < m; sub++) {
      final subOff = _subOffset(sub);
      final qsubOff = qOff + sub * dsub;
      for (var c = 0; c < ksub; c++) {
        var s = 0.0;
        final cOff = subOff + c * dsub;
        for (var j = 0; j < dsub; j++) {
          final diff = q[qsubOff + j] - centroids[cOff + j];
          s += diff * diff;
        }
        lut[sub * ksub + c] = s;
      }
    }
    return lut;
  }

  /// Sum the LUT contributions for a single PQ code (length [m]).
  double lookupDistance(Float32List lut, Uint8List codes, int codeOff) {
    var s = 0.0;
    for (var sub = 0; sub < m; sub++) {
      s += lut[sub * ksub + codes[codeOff + sub]];
    }
    return s;
  }
}

/// PQ-only flat index — the FAISS `IndexPQ`.
///
/// Stores each vector as [m] bytes and searches with ADC (Asymmetric
/// Distance Computation): for each query, precompute an `m * ksub`
/// lookup table, then sum [m] lookups per DB vector. Approximate but
/// dramatically smaller memory footprint.
class IndexPQ extends Index {
  IndexPQ(
    this._d, {
    required int m,
    int nbits = 8,
    int seed = 1234,
    int niter = 25,
  }) : pq = ProductQuantizer(
         d: _d,
         m: m,
         nbits: nbits,
         seed: seed,
         niter: niter,
       );

  final int _d;
  final ProductQuantizer pq;
  Uint8List _codes = Uint8List(0);
  int _n = 0;

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => Metric.l2;
  @override
  bool get isTrained => pq.isTrained;

  @override
  void train(Float32List xs) => pq.train(xs);

  @override
  void add(Float32List xs) {
    if (!pq.isTrained) throw StateError('IndexPQ.add: train first');
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final need = (_n + n) * pq.m;
    if (need > _codes.length) {
      var cap = _codes.length == 0 ? 16 * pq.m : _codes.length;
      while (cap < need) {
        cap *= 2;
      }
      final grown = Uint8List(cap);
      grown.setRange(0, _n * pq.m, _codes);
      _codes = grown;
    }
    final enc = pq.encode(xs);
    _codes.setRange(_n * pq.m, need, enc);
    _n += n;
  }

  @override
  SearchResult search(Float32List queries, int k) {
    if (!pq.isTrained) throw StateError('IndexPQ.search: train first');
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    for (var q = 0; q < nq; q++) {
      final lut = pq.buildDistanceTable(queries, qOff: q * _d);
      final topD = List<double>.filled(k, double.infinity);
      final topI = List<int>.filled(k, -1);
      for (var i = 0; i < _n; i++) {
        final di = pq.lookupDistance(lut, _codes, i * pq.m);
        insertTopK(topD, topI, di, i, true);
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
    if (!pq.isTrained) {
      throw StateError('IndexPQ.rangeSearch: train first');
    }
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    for (var q = 0; q < nq; q++) {
      final lut = pq.buildDistanceTable(queries, qOff: q * _d);
      for (var i = 0; i < _n; i++) {
        final di = pq.lookupDistance(lut, _codes, i * pq.m);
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
