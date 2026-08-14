import 'dart:typed_data';

import 'flat.dart';
import 'index.dart';
import 'kmeans.dart';
import 'metric.dart';
import 'pq.dart';

/// IVFADC — the FAISS `IndexIVFPQ`.
///
/// Combines an IVF coarse quantizer (Voronoi cells) with a Product
/// Quantizer that encodes the **residual** (`x - centroid_of_cell`).
/// This is the go-to FAISS index for large collections: memory is
/// dominated by `m` bytes per vector, and only `nprobe/nlist` of the
/// database is scanned per query.
///
/// Search per query:
///  1. Find [nprobe] closest coarse cells.
///  2. For each such cell `c`, residualize the query
///     `q_r = q - centroid[c]` and precompute an ADC lookup table.
///  3. Scan that cell's PQ codes; distance ≈ `||q_r - decode(code)||²`
///     which equals `||q - (centroid[c] + decoded_residual)||²`, the
///     asymmetric distance to the reconstruction.
class IndexIVFPQ extends Index {
  IndexIVFPQ(
    this._d, {
    required this.nlist,
    required int m,
    int nbits = 8,
    this.nprobe = 1,
    int seed = 1234,
    int niter = 25,
  }) : _quantizer = Kmeans(d: _d, k: nlist, niter: niter, seed: seed),
       pq = ProductQuantizer(
         d: _d,
         m: m,
         nbits: nbits,
         seed: seed + 1,
         niter: niter,
       );

  final int _d;
  final int nlist;
  int nprobe;
  final Kmeans _quantizer;
  final ProductQuantizer pq;

  bool _trained = false;
  int _n = 0;

  late final List<Uint8List> _invCodes = List<Uint8List>.generate(
    nlist,
    (_) => Uint8List(0),
  );
  late final List<Int32List> _invIds = List<Int32List>.generate(
    nlist,
    (_) => Int32List(0),
  );
  late final List<int> _invCounts = List<int>.filled(nlist, 0);

  @override
  int get d => _d;
  @override
  int get ntotal => _n;
  @override
  Metric get metric => Metric.l2;
  @override
  bool get isTrained => _trained;

  Float32List get centroids => _quantizer.centroids;

  @override
  void train(Float32List xs) {
    checkVectorLength(xs, what: 'train xs');
    _quantizer.train(xs);
    // Train PQ on residuals — matches FAISS's `IndexIVFPQ::train_residual`.
    final n = xs.length ~/ _d;
    final residuals = Float32List(n * _d);
    for (var i = 0; i < n; i++) {
      final cell = _quantizer.assign(xs, offset: i * _d);
      final cBase = cell * _d;
      final vBase = i * _d;
      for (var j = 0; j < _d; j++) {
        residuals[vBase + j] = xs[vBase + j] - _quantizer.centroids[cBase + j];
      }
    }
    pq.train(residuals);
    _trained = true;
  }

  @override
  void add(Float32List xs) {
    if (!_trained) throw StateError('IndexIVFPQ.add: train first');
    checkVectorLength(xs);
    final n = xs.length ~/ _d;
    final residual = Float32List(_d);
    for (var i = 0; i < n; i++) {
      final cell = _quantizer.assign(xs, offset: i * _d);
      final cBase = cell * _d;
      final vBase = i * _d;
      for (var j = 0; j < _d; j++) {
        residual[j] = xs[vBase + j] - _quantizer.centroids[cBase + j];
      }
      final code = pq.encode(residual);
      _pushCoded(cell, code, _n + i);
    }
    _n += n;
  }

  void _pushCoded(int cell, Uint8List code, int id) {
    final count = _invCounts[cell];
    if ((count + 1) * pq.m > _invCodes[cell].length) {
      final cap = _invCodes[cell].length == 0
          ? 4 * pq.m
          : _invCodes[cell].length * 2;
      final grownC = Uint8List(cap);
      grownC.setRange(0, count * pq.m, _invCodes[cell]);
      _invCodes[cell] = grownC;
      final grownI = Int32List(cap ~/ pq.m);
      grownI.setRange(0, count, _invIds[cell]);
      _invIds[cell] = grownI;
    }
    _invCodes[cell].setRange(count * pq.m, (count + 1) * pq.m, code);
    _invIds[cell][count] = id;
    _invCounts[cell] = count + 1;
  }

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
    if (!_trained) throw StateError('IndexIVFPQ.search: train first');
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final dists = Float32List(nq * k);
    final labs = Int32List(nq * k);
    for (var i = 0; i < labs.length; i++) {
      labs[i] = -1;
    }
    final qResidual = Float32List(_d);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      final cells = _probeCells(queries, qOff);
      final topD = List<double>.filled(k, double.infinity);
      final topI = List<int>.filled(k, -1);
      for (final cell in cells) {
        final cBase = cell * _d;
        for (var j = 0; j < _d; j++) {
          qResidual[j] = queries[qOff + j] - _quantizer.centroids[cBase + j];
        }
        final lut = pq.buildDistanceTable(qResidual);
        final codes = _invCodes[cell];
        final ids = _invIds[cell];
        final count = _invCounts[cell];
        for (var i = 0; i < count; i++) {
          final di = pq.lookupDistance(lut, codes, i * pq.m);
          insertTopK(topD, topI, di, ids[i], true);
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
    if (!_trained) throw StateError('IndexIVFPQ.rangeSearch: train first');
    checkVectorLength(queries, what: 'queries');
    final nq = queries.length ~/ _d;
    final labsBuf = <int>[];
    final distsBuf = <double>[];
    final lims = List<int>.filled(nq + 1, 0);
    final qResidual = Float32List(_d);
    for (var q = 0; q < nq; q++) {
      final qOff = q * _d;
      for (final cell in _probeCells(queries, qOff)) {
        final cBase = cell * _d;
        for (var j = 0; j < _d; j++) {
          qResidual[j] = queries[qOff + j] - _quantizer.centroids[cBase + j];
        }
        final lut = pq.buildDistanceTable(qResidual);
        final codes = _invCodes[cell];
        final ids = _invIds[cell];
        final count = _invCounts[cell];
        for (var i = 0; i < count; i++) {
          final di = pq.lookupDistance(lut, codes, i * pq.m);
          if (di <= radius) {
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
      _invCodes[c] = Uint8List(0);
      _invIds[c] = Int32List(0);
      _invCounts[c] = 0;
    }
    _n = 0;
  }
}
