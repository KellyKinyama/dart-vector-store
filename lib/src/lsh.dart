import 'dart:math' as math;
import 'dart:typed_data';

import 'index.dart';
import 'metric.dart';

/// Locality-Sensitive Hashing — the FAISS `IndexLSH`.
///
/// Each vector is projected onto [nbits] hyperplanes (rows of a
/// random Gaussian rotation matrix) and reduced to a bit per plane
/// (`sign(<v, r_i>)`). Distances between codes are Hamming distances,
/// packed into bytes for popcount.
///
/// This is the classic sign-projection LSH. Unlike full E2LSH it
/// doesn't produce buckets; every DB code is scanned. That still beats
/// float scans because comparing a `nbits/8`-byte code is dramatically
/// cheaper than a d-dim L2.
class IndexLSH extends Index {
  IndexLSH(this._d, {required this.nbits, int seed = 1234})
    : _codeSize = (nbits + 7) ~/ 8,
      _projectors = _randomGaussianMatrix(nbits, _d, seed);

  final int _d;
  final int nbits;
  final int _codeSize;
  final Float32List _projectors;
  Uint8List _codes = Uint8List(0);
  int _n = 0;

  int get codeSize => _codeSize;

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => Metric.l2; // distances reported as Hamming
  @override
  bool get isTrained => true;

  static Float32List _randomGaussianMatrix(int rows, int cols, int seed) {
    final rng = math.Random(seed);
    final out = Float32List(rows * cols);
    // Box-Muller for standard normal samples — the projectors don't
    // need to be strictly orthogonal for sign-LSH to work well.
    for (var i = 0; i < rows * cols; i += 2) {
      final u1 = rng.nextDouble().clamp(1e-12, 1.0);
      final u2 = rng.nextDouble();
      final r = math.sqrt(-2.0 * math.log(u1));
      final theta = 2.0 * math.pi * u2;
      out[i] = r * math.cos(theta);
      if (i + 1 < out.length) out[i + 1] = r * math.sin(theta);
    }
    return out;
  }

  @override
  void train(Float32List xs) {
    /* projectors are data-independent */
  }

  /// Encode a single vector at `[xs+offset..+d]` into [_codeSize] bytes
  /// written to [dst+dstOffset..].
  void _encodeOne(Float32List xs, int offset, Uint8List dst, int dstOffset) {
    for (var b = 0; b < _codeSize; b++) {
      dst[dstOffset + b] = 0;
    }
    for (var i = 0; i < nbits; i++) {
      var s = 0.0;
      final row = i * _d;
      for (var j = 0; j < _d; j++) {
        s += _projectors[row + j] * xs[offset + j];
      }
      if (s > 0) {
        dst[dstOffset + (i >> 3)] |= (1 << (i & 7));
      }
    }
  }

  @override
  void add(Float32List xs) {
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final need = (_n + n) * _codeSize;
    if (need > _codes.length) {
      var cap = _codes.length == 0 ? 16 * _codeSize : _codes.length;
      while (cap < need) {
        cap *= 2;
      }
      final grown = Uint8List(cap);
      grown.setRange(0, _n * _codeSize, _codes);
      _codes = grown;
    }
    for (var i = 0; i < n; i++) {
      _encodeOne(xs, i * _d, _codes, (_n + i) * _codeSize);
    }
    _n += n;
  }

  /// Kernighan popcount — one iteration per set bit.
  static int _popcount(int x) {
    var v = x;
    var c = 0;
    while (v != 0) {
      v &= v - 1;
      c++;
    }
    return c;
  }

  int _hamming(Uint8List a, int aOff, Uint8List b, int bOff) {
    var s = 0;
    for (var i = 0; i < _codeSize; i++) {
      s += _popcount(a[aOff + i] ^ b[bOff + i]);
    }
    return s;
  }

  @override
  SearchResult search(Float32List queries, int k) {
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    final qcode = Uint8List(_codeSize);
    for (var q = 0; q < nq; q++) {
      _encodeOne(queries, q * _d, qcode, 0);
      final topD = List<double>.filled(k, double.infinity);
      final topI = List<int>.filled(k, -1);
      for (var i = 0; i < _n; i++) {
        final di = _hamming(qcode, 0, _codes, i * _codeSize).toDouble();
        // Reuse the flat-index top-k insertion via inline sort.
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
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    final qcode = Uint8List(_codeSize);
    for (var q = 0; q < nq; q++) {
      _encodeOne(queries, q * _d, qcode, 0);
      for (var i = 0; i < _n; i++) {
        final di = _hamming(qcode, 0, _codes, i * _codeSize).toDouble();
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
